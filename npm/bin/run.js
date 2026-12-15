"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { spawnSync } = require("node:child_process");

const PLATFORM_PACKAGES = {
  "linux-x64": {
    pkg: "@gonkacode/gonka-code-linux-x64-gnu",
    ext: "",
  },
  "win32-x64": {
    pkg: "@gonkacode/gonka-code-win32-x64-msvc",
    ext: ".exe",
  },
  "darwin-arm64": {
    pkg: "@gonkacode/gonka-code-darwin-arm64",
    ext: "",
  },
};

function platformKey() {
  const key = `${process.platform}-${process.arch}`;
  if (PLATFORM_PACKAGES[key]) {
    return key;
  }
  throw new Error(
    `unsupported platform ${key}. Supported platforms: linux-x64 (glibc), win32-x64, darwin-arm64`,
  );
}

function resolveBinary(command) {
  const key = platformKey();
  const info = PLATFORM_PACKAGES[key];
  let pkgJson;
  try {
    pkgJson = require.resolve(`${info.pkg}/package.json`);
  } catch (err) {
    throw new Error(
      `missing optional dependency ${info.pkg}. Reinstall with optional dependencies enabled (for example, without --no-optional).`,
    );
  }
  const binary = path.join(path.dirname(pkgJson), "bin", `${command}${info.ext}`);
  if (!fs.existsSync(binary)) {
    throw new Error(`binary not found in ${info.pkg}: ${binary}`);
  }
  return binary;
}

function run(command) {
  let binary;
  try {
    binary = resolveBinary(command);
  } catch (err) {
    console.error(`gonka-code: ${err.message}`);
    process.exit(1);
  }

  const result = spawnSync(binary, process.argv.slice(2), {
    stdio: "inherit",
    env: process.env,
  });

  if (result.error) {
    console.error(`gonka-code: failed to launch ${binary}: ${result.error.message}`);
    process.exit(1);
  }
  if (result.signal) {
    try {
      process.kill(process.pid, result.signal);
    } catch (err) {
      process.exit(1);
    }
  }
  process.exit(result.status === null ? 1 : result.status);
}

module.exports = { run };
