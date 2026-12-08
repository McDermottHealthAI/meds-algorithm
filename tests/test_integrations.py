from types import SimpleNamespace

import pytest

from meds_algorithm.conformance import meds_dev
from meds_algorithm.integrations.meds_dev import register


@pytest.mark.parametrize(
    "expression", ["", "not real_data", "not meds_dev", "slow", "meds_dev or not meds_dev"]
)
def test_directory_does_not_opt_in_to_provisioning(tmp_path, monkeypatch, expression):
    monkeypatch.setenv("MEDS_DEV_DIR", str(tmp_path))
    monkeypatch.setattr(meds_dev, "run", lambda *args, **kwargs: pytest.fail("must not provision"))
    request = SimpleNamespace(config=SimpleNamespace(getoption=lambda *args, **kwargs: expression))
    with pytest.raises(pytest.skip.Exception, match="explicitly select"):
        meds_dev.provision_meds_dev(request, None)


def test_registration_is_per_profile_and_rejects_escape(tmp_path):
    algorithm = tmp_path / "algorithm"
    (algorithm / "algorithms/probe").mkdir(parents=True)
    (algorithm / "algorithms/probe/model.yaml").write_text("profile: probe\n")
    (algorithm / "requirements.txt").write_text("-e .\n")
    dev = tmp_path / "dev"
    (dev / "src/MEDS_DEV/models").mkdir(parents=True)
    with pytest.raises(ValueError):
        register(algorithm, dev, "../escape", "probe")
    target = register(algorithm, dev, "family", "probe")
    assert target.name == "family__probe"
    assert str(algorithm) in (target / "requirements.txt").read_text()


def test_registration_writes_an_unquoted_editable_file_url(tmp_path):
    # uv treats quotes in a requirements file literally; a percent-encoded file URL survives spaces.
    algorithm = tmp_path / "my algorithm"
    (algorithm / "algorithms/supervised").mkdir(parents=True)
    (algorithm / "algorithms/supervised/model.yaml").write_text("profile: supervised\n")
    (algorithm / "requirements.txt").write_text("numpy\n-e .\n")
    dev = tmp_path / "dev"
    (dev / "src/MEDS_DEV/models").mkdir(parents=True)
    target = register(algorithm, dev, "family", "supervised")
    lines = (target / "requirements.txt").read_text().splitlines()
    assert lines == ["numpy", f"-e {algorithm.resolve().as_uri()}"]
    assert "%20" in lines[1] and '"' not in lines[1]


def _checkout(root, steps=None):
    (root / "src/MEDS_DEV/configs").mkdir(parents=True)
    (root / "src/MEDS_DEV/configs/_run_model.yaml").write_text("predicates_path: null\n")
    if steps is not None:
        (root / "src/MEDS_DEV/models").mkdir(parents=True)
        (root / "src/MEDS_DEV/models/steps.py").write_text(steps)
    return root


def test_meds_dev_capabilities_follow_the_steps_format(tmp_path):
    with pytest.raises(AssertionError, match="not a MEDS-DEV source checkout"):
        meds_dev.assert_meds_dev_predicates_capability(tmp_path / "missing")
    old = _checkout(tmp_path / "old")
    with pytest.raises(AssertionError, match="PR #380"):
        meds_dev.assert_meds_dev_predicates_capability(old)
    partial = _checkout(tmp_path / "partial", 'COMMON = {"predicates_path"}\n')
    meds_dev.assert_meds_dev_predicates_capability(partial)
    with pytest.raises(AssertionError, match="PR #330"):
        meds_dev.assert_meds_dev_task_criteria_capability(partial)
    full = _checkout(tmp_path / "full", 'COMMON = {"predicates_path"}\nTASK = {"task_criteria_path"}\n')
    meds_dev.assert_meds_dev_task_criteria_capability(full)


def _descriptor(root, text):
    (root / "algorithms/finetune").mkdir(parents=True, exist_ok=True)
    (root / "algorithms/finetune/model.yaml").write_text(text)
    return SimpleNamespace(root=root)


@pytest.mark.parametrize(
    ("text", "valid"),
    [
        (
            "metadata: {display_name: Example (fine-tuned), description: d, contacts: [{name: n}]}\n"
            "profile: finetune\n"
            "steps: {preprocess_data: a, pretrain: b, train_finetune: c, predict_finetune: d}\n",
            True,
        ),
        (  # preprocess_data is optional
            "metadata: {description: d, contacts: [{name: n}]}\nprofile: finetune\n"
            "steps: {pretrain: b, train_finetune: c, predict_finetune: d}\n",
            True,
        ),
        (  # the retired commands format
            "metadata: {description: d, contacts: [{name: n}]}\n"
            "commands: {supervised: {train: a, predict: b}}\n",
            False,
        ),
        (  # another profile
            "metadata: {description: d, contacts: [{name: n}]}\nprofile: supervised\n"
            "steps: {pretrain: b, train_finetune: c, predict_finetune: d}\n",
            False,
        ),
        (  # a missing step
            "metadata: {description: d, contacts: [{name: n}]}\nprofile: finetune\n"
            "steps: {pretrain: b, predict_finetune: d}\n",
            False,
        ),
        (  # a blank display name
            "metadata: {display_name: ' ', description: d, contacts: [{name: n}]}\nprofile: finetune\n"
            "steps: {pretrain: b, train_finetune: c, predict_finetune: d}\n",
            False,
        ),
    ],
)
def test_descriptor_check_follows_meds_dev_steps_format(tmp_path, text, valid):
    from meds_algorithm.conformance.suite import AlgorithmConformanceTests

    case = _descriptor(tmp_path, text)
    check = AlgorithmConformanceTests().test_algorithm_yaml_is_a_meds_dev_descriptor
    if valid:
        check(case, "finetune")
    else:
        with pytest.raises(AssertionError):
            check(case, "finetune")
