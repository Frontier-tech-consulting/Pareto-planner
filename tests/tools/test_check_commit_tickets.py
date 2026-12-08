"""The commit↔ticket gate: a guard on the process, tested like any other code.

The guard exists because branch protection is unavailable on this private repository (GitHub returns 403 for
both `branches/main/protection` and `rulesets`), so "push to main" had nothing stopping it and eleven commits
landed unreviewed. These tests drive the checker against **real temporary git repositories**, because the part
that broke was the integration with git, not the message parsing.
"""

from __future__ import annotations

import json
import pathlib
import subprocess

import pytest
from tools.check_commit_tickets import (
    Commit,
    check_commits,
    commits_in_range,
    load_tickets,
    main,
)

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------------------------
# Fixtures: a throwaway repository with real commits
# ---------------------------------------------------------------------------------------------


def _git(repo: pathlib.Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=False,
        env={
            "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "t@example.com",
            "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null",
            "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
            "HOME": str(repo),
        },
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.fixture
def repo(tmp_path: pathlib.Path) -> pathlib.Path:
    """A repository with one base commit, ready for the test's own commits."""
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "file.txt").write_text("base\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "chore: base", "-m", "Refs: #1")
    return tmp_path


def _commit(repo: pathlib.Path, message: str, *, filename: str = "file.txt", content: str = "") -> str:
    (repo / filename).write_text(content or f"{filename}-{len(list(repo.iterdir()))}\n")
    _git(repo, "add", ".")
    # ``-m`` per paragraph: the first is the subject, the rest is the body.
    parts = message.split("\n\n")
    args = ["commit", "-q"]
    for part in parts:
        args += ["-m", part]
    _git(repo, *args)
    return _git(repo, "rev-parse", "HEAD").strip()


def _tickets(tmp_path: pathlib.Path, mapping: dict[int, str]) -> pathlib.Path:
    path = tmp_path / "tickets.json"
    path.write_text(json.dumps([{"number": n, "state": s} for n, s in mapping.items()]))
    return path


# ---------------------------------------------------------------------------------------------
# Message parsing and the three rules
# ---------------------------------------------------------------------------------------------


def test_a_conventional_commit_naming_an_open_ticket_passes(repo: pathlib.Path):
    sha = _commit(repo, "feat(edge): add the qnn adapter\n\nRefs: #33")
    report = check_commits(commits_in_range("HEAD~1", "HEAD", cwd=repo), tickets={33: "OPEN"})
    assert report.ok, report.violations
    assert report.checked[0].sha == sha
    assert report.checked[0].tickets() == (33,)


def test_a_commit_without_a_ticket_is_refused(repo: pathlib.Path):
    _commit(repo, "fix: retry the loader")
    report = check_commits(commits_in_range("HEAD~1", "HEAD", cwd=repo), tickets={})
    assert [v.reason for v in report.violations] == ["no_ticket"]


def test_a_commit_naming_a_closed_ticket_is_refused(repo: pathlib.Path):
    """Shipping to a finished ticket means the work has no owner."""
    _commit(repo, "feat: something\n\nCloses #31")
    report = check_commits(commits_in_range("HEAD~1", "HEAD", cwd=repo), tickets={31: "CLOSED"})
    assert [v.reason for v in report.violations] == ["closed_ticket"]
    assert "#31" in report.violations[0].detail


def test_a_commit_naming_a_ticket_that_does_not_exist_is_refused(repo: pathlib.Path):
    _commit(repo, "docs: note\n\nRefs: #9999")
    report = check_commits(commits_in_range("HEAD~1", "HEAD", cwd=repo), tickets={})
    assert [v.reason for v in report.violations] == ["unknown_ticket"]


def test_a_non_conventional_subject_is_refused_even_with_a_ticket(repo: pathlib.Path):
    _commit(repo, "updated stuff\n\nRefs: #33")
    report = check_commits(commits_in_range("HEAD~1", "HEAD", cwd=repo), tickets={33: "OPEN"})
    assert [v.reason for v in report.violations] == ["bad_subject"]


def test_several_tickets_in_one_message_are_all_checked(repo: pathlib.Path):
    _commit(repo, "test: cover the seam\n\nRefs: #33, #34")
    report = check_commits(
        commits_in_range("HEAD~1", "HEAD", cwd=repo), tickets={33: "OPEN", 34: "CLOSED"}
    )
    reasons = [v.reason for v in report.violations]
    assert reasons == ["closed_ticket"]


def test_a_merge_commit_is_exempt(repo: pathlib.Path):
    """A merge *is* the PR path, so it carries no ticket of its own."""
    _git(repo, "checkout", "-q", "-b", "feature")
    _commit(repo, "feat: work\n\nRefs: #33", filename="feature.txt")
    _git(repo, "checkout", "-q", "main")
    _commit(repo, "docs: readme", filename="readme.md")
    merge = _git(repo, "merge", "--no-ff", "-m", "Merge branch 'feature'", "feature").strip()
    commits = commits_in_range("HEAD~2", "HEAD", cwd=repo)
    report = check_commits(commits, tickets={33: "OPEN"})
    assert report.skipped_merges >= 1
    assert all(c.sha != merge for c in report.checked)


def test_the_report_renders_one_line_per_violation(repo: pathlib.Path):
    _commit(repo, "nope")
    report = check_commits(commits_in_range("HEAD~1", "HEAD", cwd=repo), tickets={})
    line = report.violations[0].describe()
    assert len(line.split()) >= 3
    assert report.violations[0].sha[:7] in line


def test_an_empty_range_is_reported_as_an_error(repo: pathlib.Path):
    from tools.check_commit_tickets import EmptyRangeError as GitError

    with pytest.raises(GitError, match="empty range"):
        commits_in_range("HEAD", "HEAD", cwd=repo)


# ---------------------------------------------------------------------------------------------
# The command line surface (what the hook and CI call)
# ---------------------------------------------------------------------------------------------


def test_cli_reads_tickets_from_a_file_and_exits_zero(repo: pathlib.Path, tmp_path: pathlib.Path):
    _commit(repo, "feat: thing\n\nRefs: #33")
    tickets = _tickets(tmp_path, {33: "OPEN"})
    code = main(
        ["--base", "HEAD~1", "--head", "HEAD", "--tickets", str(tickets), "--repo", str(repo)]
    )
    assert code == 0


def test_cli_exits_one_on_a_violation_and_names_it(repo: pathlib.Path, tmp_path: pathlib.Path, capsys):
    _commit(repo, "chore: nothing")
    tickets = _tickets(tmp_path, {})
    code = main(
        ["--base", "HEAD~1", "--head", "HEAD", "--tickets", str(tickets), "--repo", str(repo)]
    )
    assert code == 1
    out = capsys.readouterr().out
    assert "no_ticket" in out


def test_cli_json_output_is_machine_readable(repo: pathlib.Path, tmp_path: pathlib.Path, capsys):
    _commit(repo, "feat: thing\n\nRefs: #33")
    tickets = _tickets(tmp_path, {33: "OPEN"})
    code = main(
        ["--base", "HEAD~1", "--head", "HEAD", "--tickets", str(tickets), "--json", "--repo", str(repo)]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["checked"] == 1


def test_cli_tolerates_an_empty_range_only_when_asked(repo: pathlib.Path):
    assert main(["--base", "HEAD", "--head", "HEAD", "--allow-empty", "--repo", str(repo)]) == 0
    assert main(["--base", "HEAD", "--head", "HEAD", "--repo", str(repo)]) == 2


def test_allow_empty_does_not_excuse_a_bad_ref(repo: pathlib.Path):
    """The blocker: ``--allow-empty`` used to swallow every git error, so a bad base passed silently."""
    assert main(["--base", "no-such-ref", "--head", "HEAD", "--allow-empty", "--repo", str(repo)]) == 2


def test_an_empty_range_raises_its_own_type(repo: pathlib.Path):
    """``--allow-empty`` excuses exactly one condition; the type is what encodes that."""
    from tools.check_commit_tickets import EmptyRangeError

    with pytest.raises(EmptyRangeError):
        commits_in_range("HEAD", "HEAD", cwd=repo)


def test_allow_empty_with_json_stays_machine_readable(repo: pathlib.Path, capsys):
    code = main(["--base", "HEAD", "--head", "HEAD", "--allow-empty", "--json", "--repo", str(repo)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["checked"] == 0


def test_load_tickets_normalises_states(tmp_path: pathlib.Path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps([{"number": 1, "state": "open"}, {"number": 2, "state": "CLOSED"}]))
    assert load_tickets(path) == {1: "OPEN", 2: "CLOSED"}


def test_a_ticket_file_entry_without_a_state_is_refused(tmp_path: pathlib.Path):
    """Silently treating a missing state as OPEN is the "no silent defaults" violation."""
    path = tmp_path / "t.json"
    path.write_text(json.dumps([{"number": 5}]))
    with pytest.raises(ValueError, match="no 'state'"):
        load_tickets(path)


def test_a_bare_ticket_number_still_counts():
    """Demanding a keyword only teaches people to type a fake one."""
    commit = Commit(sha="a" * 40, subject="feat: x", body="#42 motivated this", parents=("b" * 40,))
    assert commit.tickets() == (42,)


def test_a_hex_colour_or_url_anchor_is_not_a_ticket():
    """`#000` and `…#12` would otherwise attribute work to a ticket nobody named."""
    commit = Commit(sha="a" * 40, subject="docs: paint it #000", body="see https://x.test/#12",
                    parents=("b" * 40,))
    assert commit.tickets() == ()


def test_a_cross_repo_reference_is_not_a_ticket_here():
    commit = Commit(sha="a" * 40, subject="fix: port", body="from other/repo#12", parents=("b" * 40,))
    assert commit.tickets() == ()


def test_keyword_form_wins_and_is_deduplicated():
    """A ``Refs:`` line is authoritative; prose elsewhere in the body is not a second owner."""
    commit = Commit(
        sha="a" * 40, subject="fix: y", body="Refs: #7, #7\n\nAlso mentions #3 in passing",
        parents=("b" * 40,),
    )
    assert commit.tickets() == (7,)


# ---------------------------------------------------------------------------------------------
# The hook itself
# ---------------------------------------------------------------------------------------------


def test_the_pre_push_hook_refuses_a_push_to_main():
    """The hook is the enforcement that travels with the clone; a comment cannot be trusted."""
    hook = pathlib.Path(__file__).resolve().parents[2] / ".githooks" / "pre-push"
    text = hook.read_text()
    assert "refs/heads/main" in text
    assert "PARETO_HOOK_BYPASS" in text, "an escape hatch must exist and be loud"
    assert "check_commit_tickets.py" in text
    assert hook.stat().st_mode & 0o111, "the hook must be executable in the repository"


def test_the_hook_is_installed_by_a_script_that_sets_core_hookspath():
    installer = pathlib.Path(__file__).resolve().parents[2] / "tools" / "install_git_hooks.sh"
    text = installer.read_text()
    assert "core.hooksPath .githooks" in text


def test_fetch_tickets_passes_the_repo_through(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    import subprocess as sp

    from tools.check_commit_tickets import fetch_tickets

    seen: dict[str, object] = {}

    def _fake(*args, **kwargs):
        seen.update(kwargs)
        return sp.CompletedProcess(args=[], returncode=0, stdout='{"state": "OPEN"}', stderr="")

    monkeypatch.setattr(sp, "run", _fake)
    assert fetch_tickets({33}, cwd=tmp_path)[33].state == "OPEN"
    assert seen["cwd"] == str(tmp_path)


def test_fetch_tickets_handles_gh_being_absent(monkeypatch: pytest.MonkeyPatch):
    import subprocess as sp

    from tools.check_commit_tickets import fetch_tickets

    def _boom(*args, **kwargs):
        raise FileNotFoundError("gh: not found")

    monkeypatch.setattr(sp, "run", _boom)
    states = fetch_tickets({33})
    assert states[33].state == "UNKNOWN"
    assert "could not run gh" in states[33].detail


def test_a_lookup_failure_is_reported_as_a_lookup_failure(tmp_path: pathlib.Path):
    """A 403 from a workflow token without ``issues: read`` is not "this ticket does not exist".

    This exact confusion happened in the first CI run of the guard: the job failed with
    ``unknown_ticket #33 does not exist`` while the ticket was open — the token simply could not read it.
    """
    from tools.check_commit_tickets import TicketState

    commit = Commit(sha="a" * 40, subject="feat: x", body="Refs: #33", parents=("b" * 40,))
    report = check_commits(
        [commit],
        tickets={33: TicketState("UNKNOWN", "could not read #33: HTTP 403 (grant `issues: read`)")},
    )
    assert [v.reason for v in report.violations] == ["unknown_ticket"]
    assert "issues: read" in report.violations[0].detail


def test_a_missing_ticket_entry_names_the_file_it_came_from(tmp_path: pathlib.Path):
    tickets = _tickets(tmp_path, {1: "OPEN"})
    commit = Commit(sha="a" * 40, subject="feat: x", body="Refs: #7", parents=("b" * 40,))
    from tools.check_commit_tickets import TicketState, load_tickets

    known = load_tickets(tickets)
    staged = {n: known.get(n, TicketState("UNKNOWN", f"#{n} is not in {tickets}")) for n in (7,)}
    report = check_commits([commit], tickets=staged)
    assert str(tickets) in report.violations[0].detail
