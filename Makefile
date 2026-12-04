# Queue GitHub-hosted engine builds from any checkout with an authenticated gh CLI.
REPO := AtomicBot-ai/atomic-engine
WORKFLOW := atomic-engines.yml
export REV

.PHONY: help build check-build status release

help:
	@echo 'make build          Queue a signed draft pre-release from main'
	@echo 'make check-build    Build unsigned Actions artifacts only'
	@echo 'make status         Show recent engine builds and their URLs'
	@echo 'make release REV=1  Queue a signed stable draft from main'

check-build:
	gh workflow run $(WORKFLOW) --repo $(REPO) --ref main

status:
	@gh run list --repo $(REPO) --workflow $(WORKFLOW) --limit 5 \
		--json status,conclusion,headBranch,url --jq '.[] | [.headBranch, .status, .conclusion, .url] | @tsv'

build release:
	@set -eu; \
	revision=$$REV; kind=r; \
	if [ "$@" = build ]; then kind=pre.; revision=$${REV:-$$(date -u +%Y%m%d%H%M%S)}; fi; \
	case "$$revision" in ''|0*|*[!0-9]*) echo 'Set REV to a positive integer, e.g. make release REV=1' >&2; exit 2;; esac; \
	sha=$$(gh api repos/$(REPO)/commits/main --jq .sha); \
	cmake=$$(gh api -H 'Accept: application/vnd.github.raw+json' "repos/$(REPO)/contents/engine/CMakeLists.txt?ref=$$sha"); \
	version=$$(printf '%s\n' "$$cmake" | sed -nE 's/^project\(strata VERSION ([0-9]+(\.[0-9]+)+) .*/\1/p'); \
	test -n "$$version" || { echo 'Cannot read the engine version from remote main' >&2; exit 1; }; \
	tag="atomic-v$$version-$$kind$$revision"; \
	gh api --method POST repos/$(REPO)/git/refs -f "ref=refs/tags/$$tag" -f "sha=$$sha" --silent; \
	echo "Queued build for draft $$tag at $$sha"
