#!/usr/bin/env node
import { execFileSync } from "node:child_process";
import {
  chmodSync,
  copyFileSync,
  cpSync,
  existsSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const npmRoot = resolve(scriptDir, "..");
const repoRoot = resolve(npmRoot, "..");

const args = process.argv.slice(2);
function argValue(name, fallback) {
  const index = args.indexOf(name);
  return index !== -1 && index + 1 < args.length ? args[index + 1] : fallback;
}

const artifactsRoot = resolve(argValue("--artifacts", join(repoRoot, "artifacts")));
const outRoot = resolve(argValue("--out", join(npmRoot, "dist")));

const BINARIES = ["gonka", "gonkacode", "gonkac", "gonka-cli"];

const TARGETS = [
  {
    artifact: "gonka-code-x86_64-unknown-linux-gnu.tar.gz",
    suffix: "linux-x64-gnu",
    label: "Linux x64 (glibc)",
    os: "linux",
    cpu: "x64",
    libc: "glibc",
    ext: "",
  },
  {
    artifact: "gonka-code-x86_64-pc-windows-msvc.zip",
    suffix: "win32-x64-msvc",
    label: "Windows x64",
    os: "win32",
    cpu: "x64",
    libc: null,
    ext: ".exe",
  },
  {
    artifact: "gonka-code-aarch64-apple-darwin.tar.gz",
    suffix: "darwin-arm64",
    label: "macOS arm64",
    os: "darwin",
    cpu: "arm64",
    libc: null,
    ext: "",
  },
];

function readVersion() {
  const lines = readFileSync(join(repoRoot, "Cargo.toml"), "utf8").split(/\r?\n/);
  let inSection = false;
  for (const line of lines) {
    if (/^\[/.test(line)) {
      inSection = line.trim() === "[workspace.package]";
      continue;
    }
    if (!inSection) continue;
    const match = line.match(/^version\s*=\s*"([^"]+)"/);
    if (match) return match[1];
  }
  throw new Error("Could not read [workspace.package] version from Cargo.toml");
}

function findFile(root, filename) {
  if (!existsSync(root)) return null;
  const stack = [root];
  while (stack.length > 0) {
    const dir = stack.pop();
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, entry.name);
      if (entry.isDirectory()) {
        stack.push(full);
      } else if (entry.name === filename) {
        return full;
      }
    }
  }
  return null;
}

function findDirectoryContaining(root, filename) {
  const stack = [root];
  while (stack.length > 0) {
    const dir = stack.pop();
    if (existsSync(join(dir, filename))) return dir;
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      if (entry.isDirectory()) stack.push(join(dir, entry.name));
    }
  }
  return null;
}

function chmodExecutable(file) {
  chmodSync(file, 0o755);
}

function mainPackageJson(version) {
  const pkg = JSON.parse(readFileSync(join(npmRoot, "package.json"), "utf8"));
  pkg.version = version;
  pkg.optionalDependencies = Object.fromEntries(
    TARGETS.map((target) => [`@gonkacode/gonka-code-${target.suffix}`, version]),
  );
  return pkg;
}

function platformPackageJson(target, version) {
  const pkg = {
    name: `@gonkacode/gonka-code-${target.suffix}`,
    version,
    description: `Gonka Code binaries for ${target.label}`,
    license: "MIT",
    repository: {
      type: "git",
      url: "git+https://github.com/mustafa8907-png/gonka-code.git",
    },
    homepage: "https://github.com/mustafa8907-png/gonka-code#readme",
    bugs: {
      url: "https://github.com/mustafa8907-png/gonka-code/issues",
    },
    os: [target.os],
    cpu: [target.cpu],
    files: ["bin/"],
  };
  if (target.libc) {
    pkg.libc = [target.libc];
  }
  return pkg;
}

function prepareMain(version) {
  const mainDir = join(outRoot, "main");
  mkdirSync(mainDir, { recursive: true });
  cpSync(join(npmRoot, "bin"), join(mainDir, "bin"), { recursive: true });
  copyFileSync(join(npmRoot, "README.md"), join(mainDir, "README.md"));
  copyFileSync(join(repoRoot, "LICENSE"), join(mainDir, "LICENSE"));
  writeFileSync(
    join(mainDir, "package.json"),
    `${JSON.stringify(mainPackageJson(version), null, 2)}\n`,
  );
  for (const file of readdirSync(join(mainDir, "bin"))) {
    chmodExecutable(join(mainDir, "bin", file));
  }
}

function preparePlatform(target, version) {
  const archive = findFile(artifactsRoot, target.artifact);
  if (!archive) {
    throw new Error(`artifact not found under ${artifactsRoot}: ${target.artifact}`);
  }

  const extractDir = join(outRoot, `.extract-${target.suffix}`);
  rmSync(extractDir, { recursive: true, force: true });
  mkdirSync(extractDir, { recursive: true });
  if (target.artifact.endsWith(".zip")) {
    execFileSync("unzip", ["-q", archive, "-d", extractDir], { stdio: "inherit" });
  } else {
    execFileSync("tar", ["-xzf", archive, "-C", extractDir], { stdio: "inherit" });
  }

  const sourceBinDir = findDirectoryContaining(extractDir, `gonka${target.ext}`);
  if (!sourceBinDir) {
    throw new Error(`gonka${target.ext} not found in ${target.artifact}`);
  }

  const platformDir = join(outRoot, `platform-${target.suffix}`);
  const binDir = join(platformDir, "bin");
  mkdirSync(binDir, { recursive: true });
  for (const binary of BINARIES) {
    const source = join(sourceBinDir, `${binary}${target.ext}`);
    if (!existsSync(source)) {
      throw new Error(`missing ${binary}${target.ext} in ${target.artifact}`);
    }
    const destination = join(binDir, `${binary}${target.ext}`);
    copyFileSync(source, destination);
    if (target.os !== "win32") {
      chmodExecutable(destination);
    }
  }
  copyFileSync(join(repoRoot, "LICENSE"), join(platformDir, "LICENSE"));
  writeFileSync(
    join(platformDir, "package.json"),
    `${JSON.stringify(platformPackageJson(target, version), null, 2)}\n`,
  );

  rmSync(extractDir, { recursive: true, force: true });
  console.log(`prepared @gonkacode/gonka-code-${target.suffix}@${version} from ${archive}`);
}

function main() {
  if (!existsSync(artifactsRoot) || !statSync(artifactsRoot).isDirectory()) {
    throw new Error(`artifacts directory not found: ${artifactsRoot}`);
  }
  const version = argValue("--version", null) || readVersion();
  if (!/^\d+\.\d+\.\d+(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$/.test(version)) {
    throw new Error(`invalid package version: ${version}`);
  }
  const only = argValue("--only", null);
  let selected = TARGETS;
  if (only) {
    const suffixes = only.split(",").map((suffix) => suffix.trim()).filter(Boolean);
    const known = new Set(TARGETS.map((target) => target.suffix));
    const unknown = suffixes.filter((suffix) => !known.has(suffix));
    if (unknown.length > 0) {
      throw new Error(`unknown --only platform suffix(es): ${unknown.join(", ")}`);
    }
    selected = TARGETS.filter((target) => suffixes.includes(target.suffix));
  }

  rmSync(outRoot, { recursive: true, force: true });
  mkdirSync(outRoot, { recursive: true });

  for (const target of selected) {
    preparePlatform(target, version);
  }
  if (args.includes("--skip-main")) {
    console.log(`prepared ${selected.length} platform package(s) in ${outRoot} (main package skipped)`);
  } else {
    prepareMain(version);
    console.log(`prepared @gonkacode/gonka-code@${version} in ${outRoot}`);
  }
}

main();
