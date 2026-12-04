# Queue GitHub-hosted engine builds from any checkout with an authenticated gh CLI.
REPO := AtomicBot-ai/PolyStrata
WORKFLOW := atomic-engines.yml
export REV

.PHONY: help build status release

help:
	@echo 'make build          Queue all five unsigned engine archives from main'
	@echo 'make status         Show recent engine builds and their URLs'
	@echo 'make release REV=1  Tag current remote main and queue a signed release'

build:
	gh workflow run $(WORKFLOW) --repo $(REPO) --ref main

status:
	@gh run list --repo $(REPO) --workflow $(WORKFLOW) --limit 5 \
		--json status,conclusion,headBranch,url --jq '.[] | [.headBranch, .status, .conclusion, .url] | @tsv'

release:
	@set -eu; \
	case "$$REV" in ''|0*|*[!0-9]*) echo 'Set REV to a positive integer, e.g. make release REV=1' >&2; exit 2;; esac; \
	sha=$$(gh api repos/$(REPO)/commits/main --jq .sha); \
	cmake=$$(gh api -H 'Accept: application/vnd.github.raw+json' "repos/$(REPO)/contents/engine/CMakeLists.txt?ref=$$sha"); \
	version=$$(printf '%s\n' "$$cmake" | sed -nE 's/^project\(strata VERSION ([0-9]+(\.[0-9]+)+) .*/\1/p'); \
	test -n "$$version" || { echo 'Cannot read the engine version from remote main' >&2; exit 1; }; \
	tag="atomic-v$$version-r$$REV"; \
	gh api --method POST repos/$(REPO)/git/refs -f "ref=refs/tags/$$tag" -f "sha=$$sha" --silent; \
	echo "Queued signed release $$tag at $$sha"
