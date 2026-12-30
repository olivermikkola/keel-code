//! `keel update`: replace this binary with the newest signed release, then ask
//! Keel Desktop (when installed) to run its own updater.

use anyhow::{bail, Context, Result};
use base64::Engine;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

/// Fixed when keel is built, never read at run time: whoever could change them
/// on a user's machine could otherwise serve their own binary.
const RELEASES: &str = match option_env!("KEEL_BUILD_RELEASES_URL") {
    Some(url) => url,
    None => "https://github.com/olivermikkola/keel-code/releases",
};
/// Its private half signs the releases. Desktop's releases have a key of their own.
const PUBKEY: &str = match option_env!("KEEL_BUILD_UPDATE_PUBKEY") {
    Some(key) => key,
    None => "dW50cnVzdGVkIGNvbW1lbnQ6IG1pbmlzaWduIHB1YmxpYyBrZXk6IDEwMEI1QTAwNTcxMDFFQzQKUldURUhoQlhBRm9MRURPUUFGeFJUeitCalAvd0IrVUcrOWJnZmN6amt4c3dsMkVtMVl0UkVwaXEK",
};
const CURRENT: &str = env!("CARGO_PKG_VERSION");
const MAX_BYTES: u64 = 200 * 1024 * 1024;

/// `keel update` and its flags. More words are a task ("update the README").
pub fn is_update_command(args: &[String]) -> bool {
    args.first().is_some_and(|a| a == "update") && args[1..].iter().all(|a| a.starts_with('-'))
}

pub fn run(args: &[String]) -> Result<()> {
    if let Some(bad) = args.iter().find(|a| *a != "--check") {
        bail!("unknown option {bad} for `keel update` (only --check is supported)");
    }
    let check = !args.is_empty();
    let cli = update_cli(check);
    if let Err(e) = &cli {
        eprintln!("Keel Code: {e:#}");
    }
    let desktop = update_desktop(check);
    if let Err(e) = &desktop {
        eprintln!("Keel Desktop: {e:#}");
    }
    if cli.is_err() || desktop.is_err() {
        std::process::exit(1);
    }
    Ok(())
}

fn update_cli(check: bool) -> Result<()> {
    let latest = latest_version()?;
    let exe = std::env::current_exe()
        .and_then(|p| p.canonicalize())
        .context("could not find where keel is installed")?;
    let mut stale = Vec::new();
    if is_newer(CURRENT, &latest) {
        if is_cargo_build(&exe) {
            println!("Keel Code {latest} is out. This copy is a build in a source folder, so update it with git pull and cargo build.");
        } else {
            stale.push(exe.clone());
        }
    }
    // Desktop prefers its own copy, which would otherwise stay on the old version.
    if let Some(copy) = desktop_dir().map(|d| d.join("cli").join("keel")) {
        let same = copy.canonicalize().is_ok_and(|c| c == exe);
        if !same && copy.is_file() && version_of(&copy).is_some_and(|v| is_newer(&v, &latest)) {
            stale.push(copy);
        }
    }
    if stale.is_empty() {
        if !is_newer(CURRENT, &latest) {
            println!("Keel Code {CURRENT} is up to date.");
        }
        return Ok(());
    }
    if check {
        println!("Keel Code {latest} is available (you have {CURRENT}). Run `keel update` to install it.");
        return Ok(());
    }
    let asset = asset_name(&latest, std::env::consts::OS, std::env::consts::ARCH)
        .context("there is no ready-made download for this computer; build it from source")?;
    println!("Downloading Keel Code {latest}...");
    let url = format!("{RELEASES}/download/v{latest}/{asset}");
    let signature = String::from_utf8(download(&format!("{url}.sig"))?)?;
    let binary = download(&url)?;
    verify(PUBKEY, &signature, &asset, &binary)?;
    for path in &stale {
        replace(path, &binary, &latest)
            .with_context(|| format!("could not update {}", path.display()))?;
        println!("Updated {} to {latest}.", path.display());
    }
    Ok(())
}

/// Desktop writes `install.json` when it starts, once it understands `--update`.
/// Older versions would open a window instead, so they are never started here.
fn update_desktop(check: bool) -> Result<()> {
    let Some(dir) = desktop_dir() else {
        return Ok(());
    };
    let Ok(raw) = std::fs::read(dir.join("install.json")) else {
        if dir.join("sessions").is_dir() {
            println!("Keel Desktop: if you use it, update it once in Settings > App updates. After that, `keel update` covers it too.");
        }
        return Ok(());
    };
    let info: Value = serde_json::from_slice(&raw).context("install.json is damaged")?;
    let Some(program) = info["program"].as_str().map(Path::new) else {
        bail!("install.json names no program");
    };
    if !program.is_absolute() || !program.is_file() {
        return Ok(()); // Uninstalled or moved since it last ran.
    }
    let mut cmd = Command::new(program);
    cmd.arg("--update");
    if check {
        cmd.arg("--check");
    }
    if !cmd.status().context("could not start it")?.success() {
        bail!("the update did not finish");
    }
    Ok(())
}

/// Keel Desktop's data folder (`dirs::data_local_dir()/keel-desktop`).
fn desktop_dir() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let base = if cfg!(target_os = "macos") {
        home?.join("Library/Application Support")
    } else {
        std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .or_else(|| Some(home?.join(".local/share")))?
    };
    Some(base.join("keel-desktop"))
}

fn is_cargo_build(exe: &Path) -> bool {
    let dir = exe.parent();
    let named = |p: Option<&Path>, names: &[&str]| {
        p.and_then(Path::file_name)
            .is_some_and(|n| names.iter().any(|x| n == *x))
    };
    named(dir, &["release", "debug"]) && named(dir.and_then(Path::parent), &["target"])
}

fn asset_name(version: &str, os: &str, arch: &str) -> Option<String> {
    let os = match os {
        "linux" => "linux",
        "macos" => "macos",
        _ => return None,
    };
    matches!(arch, "x86_64" | "aarch64").then(|| format!("keel-{version}-{os}-{arch}"))
}

fn parse_version(v: &str) -> Option<[u64; 3]> {
    let mut parts = v.trim().split('.').map(|p| p.parse().ok());
    let version = [parts.next()??, parts.next()??, parts.next()??];
    parts.next().is_none().then_some(version)
}

fn is_newer(current: &str, candidate: &str) -> bool {
    matches!((parse_version(current), parse_version(candidate)), (Some(a), Some(b)) if b > a)
}

fn agent(redirects: u32) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_global(Some(Duration::from_secs(600)))
        .max_redirects(redirects)
        .max_redirects_will_error(redirects > 0)
        .user_agent(concat!("keel/", env!("CARGO_PKG_VERSION")))
        .build()
        .into()
}

/// The newest version, from where `/releases/latest` redirects. Unlike GitHub's
/// API this has no hourly limit per address.
fn latest_version() -> Result<String> {
    let resp = agent(0)
        .get(format!("{RELEASES}/latest"))
        .call()
        .context("could not check for updates")?;
    let target = resp.headers().get("location").and_then(|v| v.to_str().ok());
    let tag = target.and_then(|t| t.rsplit_once("/tag/v")).map(|(_, v)| v);
    let version = tag.context("no release has been published yet")?;
    parse_version(version).with_context(|| format!("unexpected release version {version:?}"))?;
    Ok(version.to_string())
}

fn download(url: &str) -> Result<Vec<u8>> {
    agent(5)
        .get(url)
        .call()
        .and_then(|mut r| r.body_mut().with_config().limit(MAX_BYTES).read_to_vec())
        .with_context(|| format!("could not download {url}"))
}

/// Checks the signature and that it was made for this exact file, so an older
/// or different signed file can't be passed off as the update.
fn verify(pubkey: &str, signature: &str, asset: &str, data: &[u8]) -> Result<()> {
    let text = |b64: &str| -> Result<String> {
        let bytes = base64::engine::general_purpose::STANDARD.decode(b64.trim())?;
        Ok(String::from_utf8(bytes)?)
    };
    let key = minisign_verify::PublicKey::decode(&text(pubkey)?)?;
    let signature = text(signature)
        .and_then(|s| Ok(minisign_verify::Signature::decode(&s)?))
        .context("the update's signature is unreadable, so it was not installed")?;
    key.verify(data, &signature, false)
        .ok()
        .context("the download failed its signature check, so it was not installed")?;
    let signed_name = signature
        .trusted_comment()
        .split('\t')
        .find_map(|field| field.strip_prefix("file:"));
    if signed_name != Some(asset) {
        bail!("the download was signed as a different file, so it was not installed");
    }
    Ok(())
}

fn version_of(program: &Path) -> Option<String> {
    let out = Command::new(program).arg("--version").output().ok()?;
    let text = String::from_utf8(out.stdout).ok()?;
    Some(text.trim().strip_prefix("keel ")?.to_string())
}

/// Writes the new binary beside the old one, checks that it starts, then swaps
/// it in with one rename: an interrupted update leaves the old version working.
fn replace(path: &Path, binary: &[u8], version: &str) -> Result<()> {
    let new = path.with_file_name(format!(".keel-update-{}", std::process::id()));
    let result = (|| {
        std::fs::write(&new, binary)?;
        std::fs::set_permissions(&new, std::fs::metadata(path)?.permissions())?;
        if version_of(&new).as_deref() != Some(version) {
            bail!("the new version does not start on this computer; the old one was kept");
        }
        Ok(std::fs::rename(&new, path)?)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&new);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_bare_update_is_the_command() {
        let is = |s: &str| is_update_command(&s.split(' ').map(String::from).collect::<Vec<_>>());
        assert!(is("update") && is("update --check"));
        assert!(!is("update the README") && !is("updates"));
    }

    #[test]
    fn versions_compare_as_numbers() {
        assert!(is_newer("0.9.0", "0.10.0") && is_newer("0.0.1", "0.1.0"));
        assert!(!is_newer("0.1.0", "0.1.0") && !is_newer("0.2.0", "0.1.9"));
        assert!(!is_newer("0.1.0", "9.0.0/../x") && !is_newer("0.1.0", "9.0"));
    }

    // Signed with a throwaway key by `tauri signer sign`, as the release workflow does.
    const TEST_KEY: &str = "dW50cnVzdGVkIGNvbW1lbnQ6IG1pbmlzaWduIHB1YmxpYyBrZXk6IEMzNjM5OTNCRThDRjIxQTAKUldTZ0ljL29PNWxqd3cxbzZ5VXdwVldIdFkzcWdzalZDcm9Cc2N1V1JnUGlPbTNCenpaMFozOTkK";
    const TEST_SIG: &str = "dW50cnVzdGVkIGNvbW1lbnQ6IHNpZ25hdHVyZSBmcm9tIHRhdXJpIHNlY3JldCBrZXkKUlVTZ0ljL29PNWxqdzVnM2c2aG8vUGxkcGRWWnRlTWVyek5GNVlMdzV6RFI3WHdJRlA1U1BPL2RUbFZTTkFFK3o0TFN3Ri9wR2VUbTNCU2pmU1dVUHJXMXZ5SnBocVY0a3dBPQp0cnVzdGVkIGNvbW1lbnQ6IHRpbWVzdGFtcDoxNzk4NTgyMzY3CWZpbGU6a2VlbC05LjkuOS1saW51eC14ODZfNjQKVVBlNjJDc0U4VmxMSkt2Q2NSKy9MK3A2a29LZHRlT1JZL1pBWGdhWFMxbkxaZlc5QjZ6NDRSai9SRytHUWZjK3FSaG1FakJjZXBXK0laSUZJNzAwQUE9PQo=";

    #[test]
    fn only_the_signed_file_under_its_own_name_is_accepted() {
        let ok = |name: &str, data: &[u8]| verify(TEST_KEY, TEST_SIG, name, data);
        ok("keel-9.9.9-linux-x86_64", b"new keel\n").unwrap();
        let tampered = ok("keel-9.9.9-linux-x86_64", b"bad keel\n").unwrap_err();
        assert!(tampered.to_string().contains("signature check"));
        let renamed = ok("keel-10.0.0-linux-x86_64", b"new keel\n").unwrap_err();
        assert!(renamed.to_string().contains("different file"));
        assert!(verify(PUBKEY, TEST_SIG, "keel-9.9.9-linux-x86_64", b"new keel\n").is_err());
    }

    // Made with the release key itself, so a wrong PUBKEY fails here.
    const RELEASE_SIG: &str = "dW50cnVzdGVkIGNvbW1lbnQ6IHNpZ25hdHVyZSBmcm9tIHRhdXJpIHNlY3JldCBrZXkKUlVURUhoQlhBRm9MRU9vM1ZSZElSMTJHbE9PSkNod1Nrd3NNTmxha3liZHhJUlVPTlIvZThEQVF3MmVzOFlsZkVDU2xPZ1hJVk1NdmRUTEowVGRMcDJSaEhENXZxZCtPRFFjPQp0cnVzdGVkIGNvbW1lbnQ6IHRpbWVzdGFtcDoxNzk4NTkwNjAzCWZpbGU6a2VlbC1zaWduaW5nLXRlc3QudHh0Cjg5Zk1JYnhSS0kyT2JMeDNSS3picFpaUDhrdS9vSlVNV1RuVHlGbE9xR2FFZ1B2aHNiT3d5dXNlUU1uNzE0WjRVdU8xeWhZZU1NK2t4NTQrNUh3OENnPT0K";

    #[test]
    fn the_built_in_key_accepts_the_release_key() {
        let name = "keel-signing-test.txt";
        verify(PUBKEY, RELEASE_SIG, name, b"keel-code signing test\n").unwrap();
        assert!(verify(PUBKEY, RELEASE_SIG, name, b"keel-code signing tesT\n").is_err());
    }

    #[test]
    fn a_new_binary_that_does_not_start_leaves_the_old_one() {
        let dir = std::env::temp_dir().join(format!("keel_update_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let exe = dir.join("keel");
        std::fs::write(&exe, "old").unwrap();
        assert!(replace(&exe, b"not a program", "9.9.9").is_err());
        assert_eq!(std::fs::read(&exe).unwrap(), b"old");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
