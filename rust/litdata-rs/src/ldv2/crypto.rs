//! Domain-separated `AES-256-GCM`, `HKDF-SHA256`, `FooterAuthTag`, and `LDSMAuthTag`
//! cryptography matching Contract 1 §4.2 and Contract 2 §4.1 Rev 10.

use std::collections::HashMap;
use std::fmt;

use hkdf::Hkdf;
use hmac::{Hmac, Mac};
use ring::aead::{Aad, LessSafeKey, Nonce as RingNonce, UnboundKey, AES_256_GCM};
use sha2::Sha256;
use subtle::ConstantTimeEq;
use zeroize::{Zeroize, Zeroizing};

use crate::ldv2::format::{Ldv2Error, Ldv2Result, FORMAT_MAJOR};

type HmacSha256 = Hmac<Sha256>;

// Stream kinds partitioning the 96-bit AES-GCM nonce space (Contract 1 §4.2)
pub const STREAM_KIND_COLUMN_DATA: u16 = 0;
pub const STREAM_KIND_GROUP_DATA: u16 = 1;
pub const STREAM_KIND_COLUMN_VALIDITY: u16 = 2;
pub const STREAM_KIND_COLUMN_FRAME_TABLE: u16 = 4;
pub const STREAM_KIND_GROUP_FRAME_TABLE: u16 = 5;

pub const GCM_TAG_SIZE: usize = 16;
pub const AAD_SIZE: usize = 44;

/// Ring of 256-bit Data Encryption Keys indexed by non-zero `key_id`.
#[derive(Clone, Default)]
pub struct KeyRing {
    keys: HashMap<u32, Zeroizing<[u8; 32]>>,
}

impl fmt::Debug for KeyRing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut ids: Vec<u32> = self.keys.keys().copied().collect();
        ids.sort_unstable();
        f.debug_struct("KeyRing").field("key_ids", &ids).finish()
    }
}

impl KeyRing {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, key_id: u32, dek: [u8; 32]) -> Ldv2Result<()> {
        if key_id == 0 {
            return Err(Ldv2Error::InvalidArgument(
                "key_id 0 is reserved for unencrypted chunks".into(),
            ));
        }
        self.keys.insert(key_id, Zeroizing::new(dek));
        Ok(())
    }

    pub fn insert_slice(&mut self, key_id: u32, dek: &[u8]) -> Ldv2Result<()> {
        if key_id == 0 {
            return Err(Ldv2Error::InvalidArgument(
                "key_id 0 is reserved for unencrypted chunks".into(),
            ));
        }
        if dek.len() != 32 {
            return Err(Ldv2Error::InvalidArgument(
                "DEK must be exactly 32 bytes".into(),
            ));
        }
        let mut z = Zeroizing::new([0u8; 32]);
        z.copy_from_slice(dek);
        self.keys.insert(key_id, z);
        Ok(())
    }

    pub fn get(&self, key_id: u32) -> Ldv2Result<&[u8; 32]> {
        self.keys.get(&key_id).map(|k| &**k).ok_or_else(|| {
            Ldv2Error::Crypto(format!("encryption key_id {key_id} not found in KeyRing"))
        })
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

/// Per-chunk derived cryptographic material (strictly separated via one-shot HKDF-SHA256).
/// Uses `ring::aead::AES_256_GCM` for hardware-accelerated ARMv8-CE & x86 AES-NI assembly.
pub struct ChunkKeys {
    cipher: LessSafeKey,
    base_nonce: [u8; 12],
    footer_mac_key: [u8; 32],
    chunk_uuid: [u8; 16],
}

impl Drop for ChunkKeys {
    fn drop(&mut self) {
        self.base_nonce.zeroize();
        self.footer_mac_key.zeroize();
    }
}

impl ChunkKeys {
    /// Derives `OKM[76] = HKDF-SHA256(ikm = DEK[key_id], salt = chunk_uuid, info = b"ldv2-keys-v1")`.
    pub fn derive(dek: &[u8; 32], chunk_uuid: [u8; 16]) -> Ldv2Result<Self> {
        let hk = Hkdf::<Sha256>::new(Some(&chunk_uuid), dek);
        let mut okm = Zeroizing::new([0u8; 76]);
        hk.expand(b"ldv2-keys-v1", &mut *okm)
            .map_err(|e| Ldv2Error::Crypto(format!("HKDF expand failed: {e}")))?;

        let mut frame_key = Zeroizing::new([0u8; 32]);
        frame_key.copy_from_slice(&okm[0..32]);
        let mut base_nonce = [0u8; 12];
        base_nonce.copy_from_slice(&okm[32..44]);
        let mut footer_mac_key = [0u8; 32];
        footer_mac_key.copy_from_slice(&okm[44..76]);

        let unbound = UnboundKey::new(&AES_256_GCM, &*frame_key)
            .map_err(|_| Ldv2Error::Crypto("AES-256-GCM key init failed".into()))?;
        let cipher = LessSafeKey::new(unbound);

        Ok(Self {
            cipher,
            base_nonce,
            footer_mac_key,
            chunk_uuid,
        })
    }

    /// Mathematically collision-free 96-bit nonce:
    /// `base_nonce ^ (stream_kind: u16 LE || stream_id: u32 LE || frame_id: u32 LE || 0u16)`.
    #[inline]
    pub fn derive_nonce(&self, stream_kind: u16, stream_id: u32, frame_id: u32) -> [u8; 12] {
        let mut mask = [0u8; 12];
        mask[0..2].copy_from_slice(&stream_kind.to_le_bytes());
        mask[2..6].copy_from_slice(&stream_id.to_le_bytes());
        mask[6..10].copy_from_slice(&frame_id.to_le_bytes());
        // mask[10..12] = 0u16
        let mut out = self.base_nonce;
        for i in 0..12 {
            out[i] ^= mask[i];
        }
        out
    }

    /// Builds the exact 44-byte LE Authenticated Additional Data (`AAD`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn build_aad(
        &self,
        format_major: u16,
        stream_kind: u16,
        stream_id: u32,
        frame_id: u32,
        first_row: u32,
        row_count: u32,
        codec_id: u8,
        codec_param: u8,
        uncomp_len: u32,
    ) -> [u8; AAD_SIZE] {
        let mut aad = [0u8; AAD_SIZE];
        aad[0..16].copy_from_slice(&self.chunk_uuid);
        aad[16..18].copy_from_slice(&format_major.to_le_bytes());
        aad[18..20].copy_from_slice(&stream_kind.to_le_bytes());
        aad[20..24].copy_from_slice(&stream_id.to_le_bytes());
        aad[24..28].copy_from_slice(&frame_id.to_le_bytes());
        aad[28..32].copy_from_slice(&first_row.to_le_bytes());
        aad[32..36].copy_from_slice(&row_count.to_le_bytes());
        aad[36] = codec_id;
        aad[37] = codec_param;
        // aad[38..40] = 0u16 reserved_zero
        aad[40..44].copy_from_slice(&uncomp_len.to_le_bytes());
        aad
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encrypt_stream(
        &self,
        stream_kind: u16,
        stream_id: u32,
        frame_id: u32,
        first_row: u32,
        row_count: u32,
        codec_id: u8,
        codec_param: u8,
        uncomp_len: u32,
        plaintext: &[u8],
    ) -> Ldv2Result<Vec<u8>> {
        let nonce_bytes = self.derive_nonce(stream_kind, stream_id, frame_id);
        let nonce = RingNonce::assume_unique_for_key(nonce_bytes);
        let aad = self.build_aad(
            FORMAT_MAJOR,
            stream_kind,
            stream_id,
            frame_id,
            first_row,
            row_count,
            codec_id,
            codec_param,
            uncomp_len,
        );
        let mut buf = Vec::with_capacity(plaintext.len() + GCM_TAG_SIZE);
        buf.extend_from_slice(plaintext);
        self.cipher
            .seal_in_place_append_tag(nonce, Aad::from(&aad), &mut buf)
            .map_err(|_| Ldv2Error::Crypto("AES-256-GCM encrypt failed".into()))?;
        Ok(buf)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decrypt_stream(
        &self,
        format_major: u16,
        stream_kind: u16,
        stream_id: u32,
        frame_id: u32,
        first_row: u32,
        row_count: u32,
        codec_id: u8,
        codec_param: u8,
        uncomp_len: u32,
        ciphertext_with_tag: &[u8],
    ) -> Ldv2Result<Vec<u8>> {
        if ciphertext_with_tag.len() < GCM_TAG_SIZE {
            return Err(Ldv2Error::Crypto(
                "ciphertext shorter than 16-byte GCM tag".into(),
            ));
        }
        let nonce_bytes = self.derive_nonce(stream_kind, stream_id, frame_id);
        let nonce = RingNonce::assume_unique_for_key(nonce_bytes);
        let aad = self.build_aad(
            format_major,
            stream_kind,
            stream_id,
            frame_id,
            first_row,
            row_count,
            codec_id,
            codec_param,
            uncomp_len,
        );
        let mut buf = ciphertext_with_tag.to_vec();
        let plain_len = self
            .cipher
            .open_in_place(nonce, Aad::from(&aad), &mut buf)
            .map_err(|_| {
                Ldv2Error::Crypto(format!(
                    "AES-256-GCM authentication failed (stream_kind={stream_kind}, stream_id={stream_id}, frame_id={frame_id})"
                ))
            })?
            .len();
        buf.truncate(plain_len);
        Ok(buf)
    }

    /// Decrypts a stream frame directly into a caller-provided slice `dst` without allocating an
    /// intermediate ciphertext `Vec`. `dst.len()` MUST equal `ciphertext_with_tag.len() - 16`.
    #[allow(clippy::too_many_arguments)]
    pub fn decrypt_stream_into(
        &self,
        format_major: u16,
        stream_kind: u16,
        stream_id: u32,
        frame_id: u32,
        first_row: u32,
        row_count: u32,
        codec_id: u8,
        codec_param: u8,
        uncomp_len: u32,
        ciphertext_with_tag: &[u8],
        dst: &mut [u8],
    ) -> Ldv2Result<()> {
        if ciphertext_with_tag.len() < GCM_TAG_SIZE {
            return Err(Ldv2Error::Crypto(
                "ciphertext shorter than 16-byte GCM tag".into(),
            ));
        }
        let plain_len = ciphertext_with_tag.len() - GCM_TAG_SIZE;
        if dst.len() != plain_len {
            return Err(Ldv2Error::InvalidFormat(format!(
                "decrypt_stream_into dst len {} != plaintext len {plain_len}",
                dst.len()
            )));
        }
        let nonce_bytes = self.derive_nonce(stream_kind, stream_id, frame_id);
        let nonce = RingNonce::assume_unique_for_key(nonce_bytes);
        let aad = self.build_aad(
            format_major,
            stream_kind,
            stream_id,
            frame_id,
            first_row,
            row_count,
            codec_id,
            codec_param,
            uncomp_len,
        );
        let (ct, tag_bytes) = ciphertext_with_tag.split_at(plain_len);
        dst.copy_from_slice(ct);
        let tag = ring::aead::Tag::from(<[u8; GCM_TAG_SIZE]>::try_from(tag_bytes).unwrap());
        self.cipher
            .open_in_place_separate_tag(nonce, Aad::from(&aad), tag, dst, 0..)
            .map_err(|_| {
                Ldv2Error::Crypto(format!(
                    "AES-256-GCM authentication failed (stream_kind={stream_kind}, stream_id={stream_id}, frame_id={frame_id})"
                ))
            })?;
        Ok(())
    }

    /// Computes 32-byte `FooterAuthTag`:
    /// `HMAC-SHA256(footer_mac_key, FileHeader[0..60] || Footer[0..footer_len] || footer_len_le || trailer_flags_le)`.
    pub fn compute_footer_auth_tag(
        &self,
        header_0_60: &[u8],
        footer_bytes: &[u8],
        footer_len: u32,
        trailer_flags: u32,
    ) -> Ldv2Result<[u8; 32]> {
        if header_0_60.len() != 60 {
            return Err(Ldv2Error::InvalidArgument(
                "header_0_60 must be exactly 60 bytes".into(),
            ));
        }
        let mut mac = <HmacSha256 as Mac>::new_from_slice(&self.footer_mac_key)
            .map_err(|e| Ldv2Error::Crypto(format!("HMAC init failed: {e}")))?;
        mac.update(header_0_60);
        mac.update(footer_bytes);
        mac.update(&footer_len.to_le_bytes());
        mac.update(&trailer_flags.to_le_bytes());
        let tag = mac.finalize().into_bytes();
        let mut out = [0u8; 32];
        out.copy_from_slice(&tag);
        Ok(out)
    }

    /// Constant-time `FooterAuthTag` verification.
    pub fn verify_footer_auth_tag(
        &self,
        header_0_60: &[u8],
        footer_bytes: &[u8],
        footer_len: u32,
        trailer_flags: u32,
        stored_tag: &[u8],
    ) -> Ldv2Result<()> {
        if stored_tag.len() != 32 {
            return Err(Ldv2Error::Crypto("FooterAuthTag must be 32 bytes".into()));
        }
        let expected =
            self.compute_footer_auth_tag(header_0_60, footer_bytes, footer_len, trailer_flags)?;
        if expected.ct_eq(stored_tag).unwrap_u8() != 1 {
            return Err(Ldv2Error::Crypto(
                "FooterAuthTag verification failed".into(),
            ));
        }
        Ok(())
    }
}

/// Computes verify-before-parse 32-byte `LDSMAuthTag` (Contract 2 §4.1):
/// `manifest_mac_key = HKDF-SHA256(DEK[key_id], salt = tx_id, info = b"ldv2-ldsm-mac-v1")[0..32]`
/// `LDSMAuthTag = HMAC-SHA256(manifest_mac_key, LdsmHeader[0..60] || payload)`.
pub fn compute_ldsm_auth_tag(
    dek: &[u8; 32],
    tx_id: &[u8; 16],
    ldsm_header_0_60: &[u8],
    payload: &[u8],
) -> Ldv2Result<[u8; 32]> {
    if ldsm_header_0_60.len() != 60 {
        return Err(Ldv2Error::InvalidArgument(
            "ldsm_header_0_60 must be exactly 60 bytes".into(),
        ));
    }
    let hk = Hkdf::<Sha256>::new(Some(tx_id), dek);
    let mut mac_key = Zeroizing::new([0u8; 32]);
    hk.expand(b"ldv2-ldsm-mac-v1", &mut *mac_key)
        .map_err(|e| Ldv2Error::Crypto(format!("LDSM HKDF expand failed: {e}")))?;

    let mut mac = <HmacSha256 as Mac>::new_from_slice(&*mac_key)
        .map_err(|e| Ldv2Error::Crypto(format!("LDSM HMAC init failed: {e}")))?;
    mac.update(ldsm_header_0_60);
    mac.update(payload);
    let tag = mac.finalize().into_bytes();
    let mut out = [0u8; 32];
    out.copy_from_slice(&tag);
    Ok(out)
}

/// Constant-time verify-before-parse `LDSMAuthTag` check.
pub fn verify_ldsm_auth_tag(
    dek: &[u8; 32],
    tx_id: &[u8; 16],
    ldsm_header_0_60: &[u8],
    payload: &[u8],
    stored_tag: &[u8],
) -> Ldv2Result<()> {
    if stored_tag.len() != 32 {
        return Err(Ldv2Error::Crypto("LDSMAuthTag must be 32 bytes".into()));
    }
    let expected = compute_ldsm_auth_tag(dek, tx_id, ldsm_header_0_60, payload)?;
    if expected.ct_eq(stored_tag).unwrap_u8() != 1 {
        return Err(Ldv2Error::Crypto("LDSMAuthTag verification failed".into()));
    }
    Ok(())
}
