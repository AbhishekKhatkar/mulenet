#!/usr/bin/env bash
# Push this repo to a fresh GitHub repository.
#
#   ./push_to_github.sh <your-github-username> [repo-name]
#
# Create the empty repo on github.com/new first -- public, and tick nothing
# (no README, no .gitignore, no licence; they are all already in here and an
# initialised repo is what causes the "rejected, fetch first" error).

set -euo pipefail

USER_NAME="${1:-}"
REPO="${2:-mulenet}"

if [[ -z "$USER_NAME" ]]; then
  echo "usage: ./push_to_github.sh <your-github-username> [repo-name]"
  exit 1
fi

cd "$(dirname "$0")"

if [[ ! -d .git ]]; then
  git init -b main
  git add -A
  git commit -m "MuleNet: federated, label-free money mule detection"
fi

# put the real username into the CI badge so it resolves
if grep -q "USERNAME/mulenet" README.md 2>/dev/null; then
  sed -i.bak "s|USERNAME/mulenet|${USER_NAME}/${REPO}|g" README.md && rm -f README.md.bak
  git add README.md
  git commit -q -m "point the CI badge at the real repo" || true
fi

git branch -M main
git remote remove origin 2>/dev/null || true
git remote add origin "https://github.com/${USER_NAME}/${REPO}.git"

echo
echo "pushing to https://github.com/${USER_NAME}/${REPO}"
echo
echo "  username : ${USER_NAME}"
echo "  password : a personal access token, NOT your github password"
echo "             github.com -> Settings -> Developer settings"
echo "             -> Personal access tokens -> Tokens (classic)"
echo "             -> Generate new token, tick 'repo'"
echo

git push -u origin main

echo
echo "done -> https://github.com/${USER_NAME}/${REPO}"
echo
echo "next, if you want the interactive report on a public URL:"
echo "  Settings -> Pages -> Source: main / (root) -> Save"
echo "  https://${USER_NAME}.github.io/${REPO}/artifacts/mulenet_report.html"
