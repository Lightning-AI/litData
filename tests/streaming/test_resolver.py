import datetime
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest

from litdata.streaming import resolver


def _make_aws_dc(source: str, available_in_non_aws_providers: bool = False) -> SimpleNamespace:
    return SimpleNamespace(source=source, available_in_non_aws_providers=available_in_non_aws_providers)


def _make_s3_folder_dc(source: str) -> SimpleNamespace:
    return SimpleNamespace(source=source)


def _make_data_connection(
    *,
    id: str | None = None,
    name: str | None = None,
    aws: object = None,
    gcp: object = None,
    s3_folder: object = None,
    gcs_folder: object = None,
    r2: object = None,
    type: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=id,
        name=name,
        aws=aws,
        gcp=gcp,
        s3_folder=s3_folder,
        gcs_folder=gcs_folder,
        r2=r2,
        type=type,
    )


def _make_list_data_connections_response(data_connections: list[object]) -> SimpleNamespace:
    return SimpleNamespace(data_connections=data_connections)


def _make_cloudspace(
    *,
    name: str | None = None,
    id: str | None = None,
    cluster_id: str | None = None,
    display_name: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(name=name, id=id, cluster_id=cluster_id, display_name=display_name)


def _make_list_cloud_spaces_response(cloudspaces: list[object]) -> SimpleNamespace:
    return SimpleNamespace(cloudspaces=cloudspaces)


def _make_cluster(*, id: str, bucket_name: str) -> SimpleNamespace:
    return SimpleNamespace(id=id, spec=SimpleNamespace(aws_v1=SimpleNamespace(bucket_name=bucket_name)))


def _make_list_clusters_response(clusters: list[object]) -> SimpleNamespace:
    return SimpleNamespace(clusters=clusters)


@pytest.mark.skipif(sys.platform == "win32", reason="windows isn't supported")
def test_resolve_data_connection(monkeypatch, lightning_cloud_mock):
    """Test the _resolve_data_connection helper function with caching."""
    resolver._resolve_data_connection.cache_clear()

    with pytest.raises(RuntimeError, match="`LIGHTNING_CLOUD_PROJECT_ID` couldn't be found"):
        resolver._resolve_data_connection("/teamspace/s3_connections/test_dataset")

    monkeypatch.setenv("LIGHTNING_CLOUD_PROJECT_ID", "project_id")

    client_mock = mock.MagicMock()
    client_mock.data_connection_service_list_data_connections.return_value = _make_list_data_connections_response(
        data_connections=[_make_data_connection(name="test_dataset", aws=_make_aws_dc(source="s3://test-bucket"))],
    )

    client_cls_mock = mock.MagicMock()
    client_cls_mock.return_value = client_mock
    lightning_cloud_mock.rest_client.LightningClient = client_cls_mock

    # Test successful resolution
    data_connection = resolver._resolve_data_connection("/teamspace/s3_connections/test_dataset")
    assert data_connection.name == "test_dataset"
    assert data_connection.aws.source == "s3://test-bucket"

    # Test caching - second call should use cached result
    client_mock.data_connection_service_list_data_connections.return_value = _make_list_data_connections_response(
        data_connections=[],  # Empty list should not affect cached result
    )

    cached_connection = resolver._resolve_data_connection("/teamspace/s3_connections/test_dataset")
    assert cached_connection.name == "test_dataset"  # Should still return cached result

    # Test different path (not cached)
    with pytest.raises(ValueError, match="name `other_dataset`"):
        resolver._resolve_data_connection("/teamspace/s3_connections/other_dataset")

    # Test invalid path format
    with pytest.raises(ValueError, match="Invalid dir_path format"):
        resolver._resolve_data_connection("invalid/path")


@pytest.mark.skipif(sys.platform == "win32", reason="windows isn't supported")
def test_src_resolver_s3_connections(monkeypatch, lightning_cloud_mock):
    resolver._resolve_data_connection.cache_clear()

    with pytest.raises(
        RuntimeError, match="`LIGHTNING_CLOUD_PROJECT_ID` couldn't be found from the environment variables."
    ):
        resolver._resolve_dir("/teamspace/s3_connections/imagenet")

    monkeypatch.setenv("LIGHTNING_CLOUD_PROJECT_ID", "project_id")

    client_mock = mock.MagicMock()
    client_mock.data_connection_service_list_data_connections.return_value = _make_list_data_connections_response(
        data_connections=[_make_data_connection(name="imagenet", aws=_make_aws_dc(source="s3://imagenet-bucket"))],
    )

    client_cls_mock = mock.MagicMock()
    client_cls_mock.return_value = client_mock
    lightning_cloud_mock.rest_client.LightningClient = client_cls_mock

    assert resolver._resolve_dir("/teamspace/s3_connections/imagenet").url == "s3://imagenet-bucket"
    assert resolver._resolve_dir("/teamspace/s3_connections/imagenet/train").url == "s3://imagenet-bucket/train"

    # Test missing data connection
    resolver._resolve_data_connection.cache_clear()
    client_mock = mock.MagicMock()
    client_mock.data_connection_service_list_data_connections.return_value = _make_list_data_connections_response(
        data_connections=[],
    )

    client_cls_mock = mock.MagicMock()
    client_cls_mock.return_value = client_mock
    lightning_cloud_mock.rest_client.LightningClient = client_cls_mock

    with pytest.raises(ValueError, match="name `imagenet`"):
        assert resolver._resolve_dir("/teamspace/s3_connections/imagenet")


@pytest.mark.skipif(sys.platform == "win32", reason="windows isn't supported")
def test_src_resolver_s3_connections_non_aws_providers(monkeypatch, lightning_cloud_mock):
    """S3 connections available on non-AWS providers should carry the data_connection_id.

    That id is what makes the S3 client mint temporary project-role credentials (same mechanism
    as R2 / lightning_storage). AWS-only S3 connections must leave it unset.
    """
    monkeypatch.setenv("LIGHTNING_CLOUD_PROJECT_ID", "project_id")

    # Available on non-AWS providers -> data_connection_id is threaded through.
    resolver._resolve_data_connection.cache_clear()
    client_mock = mock.MagicMock()
    client_mock.data_connection_service_list_data_connections.return_value = _make_list_data_connections_response(
        data_connections=[
            _make_data_connection(
                id="data_connection_id",
                name="imagenet",
                aws=mock.MagicMock(source="s3://imagenet-bucket", available_in_non_aws_providers=True),
            )
        ],
    )
    client_cls_mock = mock.MagicMock()
    client_cls_mock.return_value = client_mock
    lightning_cloud_mock.rest_client.LightningClient = client_cls_mock

    resolved = resolver._resolve_dir("/teamspace/s3_connections/imagenet")
    assert resolved.url == "s3://imagenet-bucket"
    assert resolved.data_connection_id == "data_connection_id"
    assert resolver._resolve_dir("/teamspace/s3_connections/imagenet/train").url == "s3://imagenet-bucket/train"

    # AWS-only (flag unset) -> no data_connection_id, so ambient credentials are used.
    resolver._resolve_data_connection.cache_clear()
    client_mock = mock.MagicMock()
    client_mock.data_connection_service_list_data_connections.return_value = _make_list_data_connections_response(
        data_connections=[
            _make_data_connection(
                id="data_connection_id",
                name="imagenet",
                aws=mock.MagicMock(source="s3://imagenet-bucket", available_in_non_aws_providers=False),
            )
        ],
    )
    client_cls_mock = mock.MagicMock()
    client_cls_mock.return_value = client_mock
    lightning_cloud_mock.rest_client.LightningClient = client_cls_mock

    resolved = resolver._resolve_dir("/teamspace/s3_connections/imagenet")
    assert resolved.url == "s3://imagenet-bucket"
    assert resolved.data_connection_id is None

    resolver._resolve_data_connection.cache_clear()


@pytest.mark.skipif(sys.platform == "win32", reason="windows isn't supported")
def test_src_resolver_studios(monkeypatch, lightning_cloud_mock):
    with pytest.raises(RuntimeError, match="`LIGHTNING_CLUSTER_ID`"):
        resolver._resolve_dir("/teamspace/studios/other_studio")

    monkeypatch.setenv("LIGHTNING_CLUSTER_ID", "cluster_id")

    with pytest.raises(RuntimeError, match="`LIGHTNING_CLOUD_PROJECT_ID`"):
        resolver._resolve_dir("/teamspace/studios/other_studio")

    monkeypatch.setenv("LIGHTNING_CLOUD_PROJECT_ID", "project_id")

    client_mock = mock.MagicMock()
    client_mock.cloud_space_service_list_cloud_spaces.return_value = _make_list_cloud_spaces_response(
        cloudspaces=[
            _make_cloudspace(name="other_studio", id="other_studio_id", cluster_id="cluster_id_of_other_studio")
        ],
    )

    client_mock.cluster_service_list_project_clusters.return_value = _make_list_clusters_response(
        clusters=[_make_cluster(id="cluster_id_of_other_studio", bucket_name="my_bucket")],
    )

    client_cls_mock = mock.MagicMock()
    client_cls_mock.return_value = client_mock
    lightning_cloud_mock.rest_client.LightningClient = client_cls_mock

    expected = "s3://my_bucket/projects/project_id/cloudspaces/other_studio_id/code/content"
    assert resolver._resolve_dir("/teamspace/studios/other_studio").url == expected
    assert resolver._resolve_dir("/teamspace/studios/other_studio/train").url == f"{expected}/train"

    datetime_mock = mock.MagicMock()
    now_mock = mock.MagicMock()
    called = False

    def fn(pattern):
        nonlocal called
        called = True
        assert pattern == "%Y-%m-%d-%H-%M-%S"
        import datetime

        return datetime.datetime(2023, 12, 1, 10, 37, 40, 281942).strftime(pattern)

    now_mock.strftime = fn
    datetime_mock.datetime.now.return_value = now_mock
    monkeypatch.setattr(resolver, "datetime", datetime_mock)
    assert (
        resolver._resolve_dir("/teamspace/studios/other_studio/{%Y-%m-%d-%H-%M-%S}").path
        == "/teamspace/studios/other_studio/2023-12-01-10-37-40"
    )
    assert called

    client_mock = mock.MagicMock()
    client_mock.cloud_space_service_list_cloud_spaces.return_value = _make_list_cloud_spaces_response(
        cloudspaces=[],
    )

    client_mock.cluster_service_list_project_clusters.return_value = _make_list_clusters_response(
        clusters=[],
    )

    client_cls_mock = mock.MagicMock()
    client_cls_mock.return_value = client_mock
    lightning_cloud_mock.rest_client.LightningClient = client_cls_mock

    with pytest.raises(ValueError, match="other_studio`"):
        resolver._resolve_dir("/teamspace/studios/other_studio")


@pytest.mark.skipif(sys.platform == "win32", reason="windows isn't supported")
def test_src_resolver_s3_folders(monkeypatch, lightning_cloud_mock):
    resolver._resolve_data_connection.cache_clear()
    monkeypatch.setenv("LIGHTNING_CLOUD_PROJECT_ID", "project_id")

    client_mock = mock.MagicMock()
    client_mock.data_connection_service_list_data_connections.return_value = _make_list_data_connections_response(
        data_connections=[
            _make_data_connection(name="debug_folder", s3_folder=_make_s3_folder_dc(source="s3://imagenet-bucket"))
        ],
    )

    client_cls_mock = mock.MagicMock()
    client_cls_mock.return_value = client_mock
    lightning_cloud_mock.rest_client.LightningClient = client_cls_mock

    expected = "s3://imagenet-bucket"
    assert resolver._resolve_dir("/teamspace/s3_folders/debug_folder").url == expected
    assert resolver._resolve_dir("/teamspace/s3_folders/debug_folder/a/b/c").url == expected + "/a/b/c"


@pytest.mark.skipif(sys.platform == "win32", reason="windows isn't supported")
def test_src_resolver_datasets(monkeypatch, lightning_cloud_mock):
    assert resolver._resolve_dir("s3://bucket_name").url == "s3://bucket_name"

    with pytest.raises(RuntimeError, match="`LIGHTNING_CLUSTER_ID`"):
        resolver._resolve_dir("/teamspace/datasets/imagenet")

    monkeypatch.setenv("LIGHTNING_CLUSTER_ID", "cluster_id")

    with pytest.raises(RuntimeError, match="`LIGHTNING_CLOUD_PROJECT_ID`"):
        resolver._resolve_dir("/teamspace/datasets/imagenet")

    monkeypatch.setenv("LIGHTNING_CLOUD_PROJECT_ID", "project_id")

    with pytest.raises(RuntimeError, match="`LIGHTNING_CLOUD_SPACE_ID`"):
        resolver._resolve_dir("/teamspace/datasets/imagenet")

    monkeypatch.setenv("LIGHTNING_CLOUD_SPACE_ID", "cloud_space_id")

    client_mock = mock.MagicMock()
    client_mock.cloud_space_service_list_cloud_spaces.return_value = _make_list_cloud_spaces_response(
        cloudspaces=[
            _make_cloudspace(name="other_studio", id="cloud_space_id", cluster_id="cluster_id_of_other_studio")
        ],
    )

    client_mock.cluster_service_list_project_clusters.return_value = _make_list_clusters_response(
        clusters=[_make_cluster(id="cluster_id_of_other_studio", bucket_name="my_bucket")],
    )

    client_cls_mock = mock.MagicMock()
    client_cls_mock.return_value = client_mock
    lightning_cloud_mock.rest_client.LightningClient = client_cls_mock

    expected = "s3://my_bucket/projects/project_id/datasets/imagenet"
    assert resolver._resolve_dir("/teamspace/datasets/imagenet").url == expected
    assert resolver._resolve_dir("/teamspace/datasets/imagenet/train").url == f"{expected}/train"

    client_mock = mock.MagicMock()
    client_mock.cloud_space_service_list_cloud_spaces.return_value = _make_list_cloud_spaces_response(
        cloudspaces=[],
    )

    client_mock.cluster_service_list_project_clusters.return_value = _make_list_clusters_response(
        clusters=[],
    )

    client_cls_mock = mock.MagicMock()
    client_cls_mock.return_value = client_mock
    lightning_cloud_mock.rest_client.LightningClient = client_cls_mock

    with pytest.raises(ValueError, match="cloud_space_id`"):
        resolver._resolve_dir("/teamspace/datasets/imagenet")


@pytest.mark.skipif(sys.platform == "win32", reason="windows isn't supported")
def test_dst_resolver_dataset_path(monkeypatch, lightning_cloud_mock):
    assert resolver._resolve_dir("something").url is None

    monkeypatch.setenv("LIGHTNING_CLUSTER_ID", "cluster_id")
    monkeypatch.setenv("LIGHTNING_CLOUD_PROJECT_ID", "project_id")
    monkeypatch.setenv("LIGHTNING_CLOUD_SPACE_ID", "cloud_space_id")

    client_mock = mock.MagicMock()

    client_mock.cluster_service_list_project_clusters.return_value = _make_list_clusters_response(
        clusters=[_make_cluster(id="cluster_id", bucket_name="my_bucket")],
    )

    client_mock.cloud_space_service_list_cloud_spaces.return_value = _make_list_cloud_spaces_response(
        cloudspaces=[_make_cloudspace(name="other_studio", id="cloud_space_id", cluster_id="cluster_id")],
    )

    client_cls_mock = mock.MagicMock()
    client_cls_mock.return_value = client_mock
    lightning_cloud_mock.rest_client.LightningClient = client_cls_mock

    boto3 = mock.MagicMock()
    client_s3_mock = mock.MagicMock()
    client_s3_mock.list_objects_v2.return_value = {"KeyCount": 1, "Contents": []}
    boto3.client.return_value = client_s3_mock
    resolver.boto3 = boto3

    assert resolver._resolve_dir("something").url is None

    client_s3_mock.list_objects_v2.return_value = {"KeyCount": 0, "Contents": []}

    assert (
        resolver._resolve_dir("/teamspace/datasets/something/else").url
        == "s3://my_bucket/projects/project_id/datasets/something/else"
    )


@pytest.mark.skipif(sys.platform == "win32", reason="windows isn't supported")
@pytest.mark.parametrize("phase", ["LIGHTNINGAPP_INSTANCE_STATE_STOPPED", "LIGHTNINGAPP_INSTANCE_STATE_COMPLETED"])
def test_execute(phase, monkeypatch, lightning_sdk_mock):
    studio = mock.MagicMock()
    studio._studio.id = "studio_id"
    studio._teamspace.id = "teamspace_id"
    studio._studio.cluster_id = "cluster_id"
    studio._studio_api.get_machine.return_value = "cpu"
    studio.owner.name = "username"
    studio._teamspace.name = "teamspace_name"
    studio.name = "studio_name"
    studio.name = "studio_name"
    job = mock.MagicMock()
    job.name = "job_name"
    job.id = "job_id"
    job.status.phase = phase
    studio._studio_api.create_data_prep_machine_job.return_value = job
    studio._studio_api._client.lightningapp_instance_service_get_lightningapp_instance.return_value = job

    monkeypatch.setattr(resolver, "_LIGHTNING_SDK_AVAILABLE", True)
    lightning_sdk_mock.Studio = mock.MagicMock(return_value=studio)

    called = False

    def print_fn(msg, file=None):
        nonlocal called
        assert (
            msg
            == "Find your job at https://lightning.ai/username/teamspace_name/studios/studio_name/app?app_id=litdata&app_tab=Runs&job_name=job_name"
        )
        called = True

    original_print = __builtins__["print"]
    monkeypatch.setattr(sys, "argv", ["test.py", "--dummy"])
    monkeypatch.setitem(__builtins__, "print", print_fn)
    assert not called
    resolver._execute("dummy", 2)
    assert called
    monkeypatch.setitem(__builtins__, "print", original_print)

    generated_args = studio._studio_api.create_data_prep_machine_job._mock_call_args_list[0].args
    assert "&& python test.py --dummy" in generated_args[0]

    generated_kwargs = studio._studio_api.create_data_prep_machine_job._mock_call_args_list[0].kwargs
    assert generated_kwargs == {
        "name": "dummy",
        "num_instances": 2,
        "studio_id": "studio_id",
        "teamspace_id": "teamspace_id",
        "cloud_account": "cluster_id",
        "machine": "cpu",
        "interruptible": False,
    }

    generated_kwargs = (
        studio._studio_api._client.lightningapp_instance_service_get_lightningapp_instance._mock_call_args_list[
            0
        ].kwargs
    )
    assert generated_kwargs == {"project_id": "teamspace_id", "id": "job_id"}


@pytest.mark.skipif(sys.platform == "win32", reason="windows isn't supported")
@pytest.mark.parametrize(("status", "should_fail"), [("Completed", False), ("Stopped", False), ("Failed", True)])
def test_execute_lightning_sdk_v2(status, should_fail, monkeypatch, lightning_sdk_mock):
    """`_execute` launches and waits via `lightning_sdk.Job.run` when `Studio._studio_api` is absent."""
    studio = SimpleNamespace(machine="CPU_X_16", cloud_account="aws-account-1")
    job = SimpleNamespace(
        name="job_v2",
        link="https://lightning.ai/org/teamspace/jobs/job_v2?app_id=mmt",
        status=status,
        wait=mock.MagicMock(),
    )
    job_cls = mock.MagicMock()
    job_cls.run.return_value = job

    monkeypatch.setattr(resolver, "_LIGHTNING_SDK_AVAILABLE", True)
    lightning_sdk_mock.Studio = mock.MagicMock(return_value=studio)
    lightning_sdk_mock.Job = job_cls
    monkeypatch.setattr(sys, "argv", ["prep.py", "--fast"])

    if should_fail:
        with pytest.raises(RuntimeError, match="job job_v2 failed!"):
            resolver._execute("my-job", 4, interruptible=True)
    else:
        resolver._execute("my-job", 4, interruptible=True)

    job.wait.assert_called_once_with()
    run_kwargs = job_cls.run.call_args.kwargs
    assert run_kwargs["name"] == "my-job"
    assert "&& python prep.py --fast" in run_kwargs["command"]
    assert run_kwargs["machine"] == "CPU_X_16"
    assert run_kwargs["studio"] is studio
    assert run_kwargs["num_machines"] == 4
    assert run_kwargs["cloud_account"] == "aws-account-1"
    assert run_kwargs["interruptible"] is True


def test_assert_dir_is_empty(monkeypatch):
    fs_provider = mock.MagicMock()
    fs_provider.is_empty = mock.MagicMock(return_value=False)
    monkeypatch.setattr(resolver, "_get_fs_provider", mock.MagicMock(return_value=fs_provider))

    with pytest.raises(RuntimeError, match="The provided output_dir"):
        resolver._assert_dir_is_empty(resolver.Dir(path="/teamspace/...", url="s3://"))

    fs_provider.is_empty = mock.MagicMock(return_value=True)

    resolver._assert_dir_is_empty(resolver.Dir(path="/teamspace/...", url="s3://"))


def test_assert_dir_has_index_file(monkeypatch):
    fs_provider = mock.MagicMock()
    fs_provider.is_empty = mock.MagicMock(return_value=False)
    monkeypatch.setattr(resolver, "_get_fs_provider", mock.MagicMock(return_value=fs_provider))

    with pytest.raises(RuntimeError, match="The provided output_dir"):
        resolver._assert_dir_has_index_file(resolver.Dir(path="/teamspace/...", url="s3://"))

    fs_provider.is_empty = mock.MagicMock(return_value=True)

    resolver._assert_dir_has_index_file(resolver.Dir(path="/teamspace/...", url="s3://"))

    fs_provider.exists = mock.MagicMock(return_value=False)

    fs_provider.is_empty = mock.MagicMock(return_value=True)

    resolver._assert_dir_has_index_file(resolver.Dir(path="/teamspace/...", url="s3://"))

    fs_provider.exists = mock.MagicMock(return_value=True)

    fs_provider.is_empty = mock.MagicMock(return_value=False)
    fs_provider.delete_file_or_directory = mock.MagicMock()

    resolver._assert_dir_has_index_file(resolver.Dir(path="/teamspace/...", url="s3://"), mode="overwrite")

    resolver._assert_dir_has_index_file(resolver.Dir(path="/teamspace/...", url="s3://"), mode="append")

    assert fs_provider.delete_file_or_directory.call_count == 1


def test_resolve_dir_absolute(tmp_path, monkeypatch):
    """Test that the directory gets resolved to an absolute path and symlinks are followed."""
    # relative path
    monkeypatch.chdir(tmp_path)
    relative = "relative"
    resolved_dir = resolver._resolve_dir(str(relative))
    assert resolved_dir.path == str(tmp_path / relative)
    assert Path(resolved_dir.path).is_absolute()
    monkeypatch.undo()

    # symlink
    src = tmp_path / "src"
    src.mkdir()
    link = tmp_path / "link"
    link.symlink_to(src)
    assert link.resolve() == src
    assert resolver._resolve_dir(str(link)).path == str(src)


def test_resolve_time_template():
    path_1 = "/logs/log_{%Y-%m}"
    path_2 = "/logs/my_logfile"
    path_3 = "/logs/log_{%Y-%m}/important"

    current_datetime = datetime.datetime.now()
    curr_year = current_datetime.year
    curr_month = current_datetime.month

    assert resolver._resolve_time_template(path_1) == f"/logs/log_{curr_year}-{curr_month:02d}"
    assert resolver._resolve_time_template(path_2) == path_2
    assert resolver._resolve_time_template(path_3) == f"/logs/log_{curr_year}-{curr_month:02d}/important"


def test_has_time_template():
    assert resolver._has_time_template("/logs/log_{%Y-%m-%d}") is True
    assert resolver._has_time_template("s3://bucket/run_{%Y-%m-%d_%H-%M-%S}") is True
    assert resolver._has_time_template("/logs/my_logfile") is False
    assert resolver._has_time_template(None) is False
    assert resolver._has_time_template(resolver.Dir(path="/logs/log_2025-05-05")) is False


@pytest.mark.skipif(sys.platform == "win32", reason="windows isn't supported")
def test_src_resolver_gcs_connections(monkeypatch, lightning_cloud_mock):
    """Test GCS connections resolver."""
    resolver._resolve_data_connection.cache_clear()

    with pytest.raises(
        RuntimeError, match="`LIGHTNING_CLOUD_PROJECT_ID` couldn't be found from the environment variables."
    ):
        resolver._resolve_dir("/teamspace/gcs_connections/my_dataset")

    monkeypatch.setenv("LIGHTNING_CLOUD_PROJECT_ID", "project_id")

    client_mock = mock.MagicMock()
    client_mock.data_connection_service_list_data_connections.return_value = _make_list_data_connections_response(
        data_connections=[_make_data_connection(name="my_dataset", gcp=mock.MagicMock(source="gs://my-gcs-bucket"))],
    )

    client_cls_mock = mock.MagicMock()
    client_cls_mock.return_value = client_mock
    lightning_cloud_mock.rest_client.LightningClient = client_cls_mock

    assert resolver._resolve_dir("/teamspace/gcs_connections/my_dataset").url == "gs://my-gcs-bucket"
    assert resolver._resolve_dir("/teamspace/gcs_connections/my_dataset/train").url == "gs://my-gcs-bucket/train"

    # Test missing data connection
    resolver._resolve_data_connection.cache_clear()
    client_mock.data_connection_service_list_data_connections.return_value = _make_list_data_connections_response(
        data_connections=[],
    )

    with pytest.raises(ValueError, match="name `my_dataset`"):
        resolver._resolve_dir("/teamspace/gcs_connections/my_dataset")


@pytest.mark.skipif(sys.platform == "win32", reason="windows isn't supported")
def test_src_resolver_gcs_folders(monkeypatch, lightning_cloud_mock):
    """Test GCS folders resolver."""
    resolver._resolve_data_connection.cache_clear()
    monkeypatch.setenv("LIGHTNING_CLOUD_PROJECT_ID", "project_id")

    client_mock = mock.MagicMock()
    client_mock.data_connection_service_list_data_connections.return_value = _make_list_data_connections_response(
        data_connections=[
            _make_data_connection(name="debug_folder", gcs_folder=mock.MagicMock(source="gs://my-gcs-bucket"))
        ],
    )

    client_cls_mock = mock.MagicMock()
    client_cls_mock.return_value = client_mock
    lightning_cloud_mock.rest_client.LightningClient = client_cls_mock

    expected = "gs://my-gcs-bucket"
    assert resolver._resolve_dir("/teamspace/gcs_folders/debug_folder").url == expected
    assert resolver._resolve_dir("/teamspace/gcs_folders/debug_folder/a/b/c").url == expected + "/a/b/c"


@pytest.mark.skipif(sys.platform == "win32", reason="windows isn't supported")
def test_src_resolver_lightning_storage(monkeypatch, lightning_cloud_mock):
    """Test lightning_storage resolver with r2 source."""
    resolver._resolve_data_connection.cache_clear()

    with pytest.raises(
        RuntimeError, match="`LIGHTNING_CLOUD_PROJECT_ID` couldn't be found from the environment variables."
    ):
        resolver._resolve_dir("/teamspace/lightning_storage/my_dataset")

    monkeypatch.setenv("LIGHTNING_CLOUD_PROJECT_ID", "project_id")

    client_mock = mock.MagicMock()
    client_mock.data_connection_service_list_data_connections.return_value = _make_list_data_connections_response(
        data_connections=[
            _make_data_connection(
                id="data_connection_id", name="my_dataset", r2=mock.MagicMock(source="r2://my-r2-bucket")
            )
        ],
    )

    client_cls_mock = mock.MagicMock()
    client_cls_mock.return_value = client_mock
    lightning_cloud_mock.rest_client.LightningClient = client_cls_mock

    expected = "r2://my-r2-bucket"
    assert resolver._resolve_dir("/teamspace/lightning_storage/my_dataset").data_connection_id == "data_connection_id"
    assert resolver._resolve_dir("/teamspace/lightning_storage/my_dataset").url == expected
    assert resolver._resolve_dir("/teamspace/lightning_storage/my_dataset/train").url == expected + "/train"

    # Test missing data connection
    resolver._resolve_data_connection.cache_clear()
    client_mock = mock.MagicMock()
    client_mock.data_connection_service_list_data_connections.return_value = _make_list_data_connections_response(
        data_connections=[],
    )

    client_cls_mock = mock.MagicMock()
    client_cls_mock.return_value = client_mock
    lightning_cloud_mock.rest_client.LightningClient = client_cls_mock

    with pytest.raises(ValueError, match="name `my_dataset`"):
        resolver._resolve_dir("/teamspace/lightning_storage/my_dataset")


@pytest.mark.skipif(sys.platform == "win32", reason="Studio paths are POSIX paths")
def test_resolver_lightning_sdk_v2_api_adapter(monkeypatch):
    """Resolver falls back cleanly to `lightning_sdk._api` when `lightning_sdk.lightning_cloud` is absent."""
    resolver._resolve_data_connection.cache_clear()

    # Force `lightning_sdk.lightning_cloud` imports to fail with ModuleNotFoundError (as in lightning-sdk >= 2026.12).
    monkeypatch.setitem(sys.modules, "lightning_sdk.lightning_cloud", None)
    monkeypatch.setitem(sys.modules, "lightning_sdk.lightning_cloud.rest_client", None)

    sdk_mod = ModuleType("lightning_sdk")
    api_mod = ModuleType("lightning_sdk._api")
    rt_mod = ModuleType("lightning_sdk._api.runtime")
    cfg_mod = ModuleType("lightning_sdk._api.runtime.config")
    tr_mod = ModuleType("lightning_sdk._api.runtime.transport")
    dc_mod = ModuleType("lightning_sdk._api.data_connection_service")
    cl_mod = ModuleType("lightning_sdk._api.cluster_service")
    cs_mod = ModuleType("lightning_sdk._api.cloud_space_service")

    class _FakeConfig:
        @classmethod
        def load(cls):
            return cls()

    class _FakeTransport:
        def __init__(self, cfg):
            self.cfg = cfg

    class _FakeDataConnectionServiceClient:
        def __init__(self, transport):
            self.transport = transport

        def list_data_connections(self, *, project_id, query=None):
            assert project_id == "proj_v2"
            return {
                "data_connections": [
                    {
                        "id": "dc_s3",
                        "name": "s3_ds",
                        "aws": {"source": "s3://v2-bucket", "availableInNonAwsProviders": True},
                    },
                    {
                        "id": "dc_r2",
                        "name": "r2_ds",
                        "r2": {"source": "r2://v2-r2-bucket"},
                    },
                ]
            }

    class _FakeClusterServiceClient:
        def __init__(self, transport):
            self.transport = transport

        def list_project_clusters(self, *, project_id, query=None):
            assert project_id == "proj_v2"
            return {
                "clusters": [
                    {
                        "id": "cl_v2",
                        "spec": {
                            "aws_v1": {"bucket_name": "v2-aws-bucket"},
                            "google_cloud_v1": {"bucket_name": "v2-gcp-bucket"},
                        },
                    }
                ]
            }

    class _FakeCloudSpaceServiceClient:
        def __init__(self, transport):
            self.transport = transport

        def list_cloud_spaces(self, *, project_id, query=None):
            assert project_id == "proj_v2"
            if (query or {}).get("page_token") == "page2":
                return {
                    "cloudspaces": [
                        {"id": "cs_2", "name": "studio_v2", "cluster_id": "cl_v2", "display_name": "Studio V2"}
                    ]
                }
            return {
                "cloudspaces": [{"id": "cs_1", "name": "other", "cluster_id": "cl_v2"}],
                "next_page_token": "page2",
            }

    cfg_mod.Config = _FakeConfig
    tr_mod.Transport = _FakeTransport
    dc_mod.DataConnectionServiceClient = _FakeDataConnectionServiceClient
    cl_mod.ClusterServiceClient = _FakeClusterServiceClient
    cs_mod.CloudSpaceServiceClient = _FakeCloudSpaceServiceClient

    for name, mod in [
        ("lightning_sdk", sdk_mod),
        ("lightning_sdk._api", api_mod),
        ("lightning_sdk._api.runtime", rt_mod),
        ("lightning_sdk._api.runtime.config", cfg_mod),
        ("lightning_sdk._api.runtime.transport", tr_mod),
        ("lightning_sdk._api.data_connection_service", dc_mod),
        ("lightning_sdk._api.cluster_service", cl_mod),
        ("lightning_sdk._api.cloud_space_service", cs_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setenv("LIGHTNING_CLOUD_PROJECT_ID", "proj_v2")
    monkeypatch.setenv("LIGHTNING_CLUSTER_ID", "cl_v2")
    monkeypatch.setenv("LIGHTNING_CLOUD_SPACE_ID", "cs_2")

    s3_dir = resolver._resolve_dir("/teamspace/s3_connections/s3_ds/train")
    assert s3_dir.url == "s3://v2-bucket/train"
    assert s3_dir.data_connection_id == "dc_s3"

    r2_dir = resolver._resolve_dir("/teamspace/lightning_storage/r2_ds/sub")
    assert r2_dir.url == "r2://v2-r2-bucket/sub"
    assert r2_dir.data_connection_id == "dc_r2"

    studio_dir = resolver._resolve_dir("/teamspace/studios/studio_v2/data")
    assert studio_dir.url == "s3://v2-aws-bucket/projects/proj_v2/cloudspaces/cs_2/code/content/data"

    monkeypatch.setenv("LIGHTNING_CLOUD_PROVIDER", "gcp")
    studio_gcp = resolver._resolve_dir("/teamspace/studios/studio_v2/data")
    assert studio_gcp.url == "gs://v2-gcp-bucket/projects/proj_v2/cloudspaces/cs_2/code/content/data"

    dataset_dir = resolver._resolve_dir("/teamspace/datasets/my_ds/split")
    assert dataset_dir.url == "s3://v2-aws-bucket/projects/proj_v2/datasets/my_ds/split"

    resolver._resolve_data_connection.cache_clear()


@pytest.mark.skipif(sys.platform == "win32", reason="Studio paths are POSIX paths")
@pytest.mark.parametrize("suffix", ["", "/train", "/train/nested"])
def test_lightning_storage_mount_stays_local(monkeypatch, suffix):
    connection = SimpleNamespace(type="mountable_data_connection", r2=None)
    monkeypatch.setattr(resolver, "_resolve_data_connection", lambda _: connection)
    path = "/teamspace/lightning_storage/example" + suffix
    assert resolver._resolve_dir(path) == resolver.Dir(path=path)


@pytest.mark.skipif(sys.platform == "win32", reason="Studio paths are POSIX paths")
@pytest.mark.parametrize("suffix", ["", "/train"])
def test_lightning_storage_object_store_keeps_remote_url(monkeypatch, suffix):
    connection = SimpleNamespace(type="r2", id="example-id", r2=SimpleNamespace(source="r2://example"))
    monkeypatch.setattr(resolver, "_resolve_data_connection", lambda _: connection)
    path = "/teamspace/lightning_storage/example" + suffix
    assert resolver._resolve_dir(path) == resolver.Dir(
        path=path, url="r2://example" + suffix, data_connection_id="example-id"
    )
