# To release a new version of K3D on PyPI:

# Before anything else - both linters and the whole suite, in the container. CI runs the
# same two linters, so this is the local shortcut rather than the only gate.
# The suite has to run in docker: the visual references are tied to the Chrome pinned in
# the image, and a host Chrome differs by enough pixels to fail every visual test.
#
# Install the JS dependencies first: the grunt linter and the suite both read js/node_modules,
# and neither creates it. A checkout that was never installed, or whose lockfile moved since it
# was, renders with whatever is on disk - which does not read as a stale install, it reads as a
# wall of failed visual tests. The tell is the direction: an older three.js draws the same
# scenes a few levels BRIGHTER than the references, because r186's energy-conservation fix only
# ever darkens. `npm ci`, not `npm install` - it installs exactly the lockfile and refuses when
# package.json disagrees with it, instead of rewriting the lock in the middle of a release.
docker compose run --rm k3d-build bash -lc "cd /opt/app/src/js && npm ci"
docker compose run --rm k3d-build bash -lc "cd /opt/app/src && python -m ruff check ."
docker compose run --rm k3d-build bash -lc "cd /opt/app/src/js && npx grunt codeStyle"
docker compose run --rm k3d-build bash -lc "cd /opt/app/src/k3d && python -m pytest"

# Then performance, on the host: a green suite says nothing about speed. The harness needs a real
# GPU and a visible browser window, so it is not in docker or CI. Measure the previous release
# against this build, open the URL it prints, tick both bundles, Start, and read the report.
python k3d/test/browser_performance/run.py --bundles <previous version> local
python k3d/test/browser_performance/run.py --report

docker compose run --rm --service-ports k3d-build bash

git add and git commit
rm -rf build
rm -rf dist
rm -rf k3d/static
rm -rf js/dist
python -m build .
# the hatch-jupyter-builder hook reruns the webpack build, so k3d/static and
# js/dist are regenerated; build the wheel BEFORE anything that needs a fresh
# editable install, or rebuild js afterwards (cd js && npm run build)
twine upload dist/*
cd js
npm publish
# prepublishOnly runs the webpack build and the manifest check
cd ../docs
make html
# k3d-jupyter.org is not built by CI: it serves whatever docs/build/html was last copied to its
# server, so the site stays on the previous release until this build is uploaded there. Check
# afterwards that a page that changed in this release shows the change.

# Then the GitHub Release, from main, after the devel -> main PR is merged. This is what
# archives the release: the Zenodo webhook listens for `release` events only, and never
# backfills, so a version released without this step is uncitable.
# The notes are the release note written for this version (what changes for users, breaking,
# performance), not --generate-notes, which only lists merged PR titles.
gh release create vX.Y.Z --repo K3D-tools/K3D-jupyter --target main --title "vX.Y.Z" --notes-file <release notes>.md

# Confirm Zenodo picked it up (a few minutes):
# -L is not optional: 3247652 is the concept DOI and answers 302 with HTML, pointing at the
# record for the version just archived. Without it this prints a JSONDecodeError.
curl -sL https://zenodo.org/api/records/3247652 | python -c "import json,sys; m=json.load(sys.stdin)['metadata']; print(m.get('version'), m.get('publication_date'))"

# conda-forge: the regro-cf-autotick-bot opens a version PR on conda-forge/k3d-feedstock a few
# hours after the PyPI upload. Merge it once its CI is green; if the Python dependencies in
# pyproject.toml changed, update the recipe's requirements in that PR first.

# Finally bump `version` and `date-released` in CITATION.cff to the version just published.
