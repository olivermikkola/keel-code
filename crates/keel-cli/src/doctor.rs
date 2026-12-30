//! `keel doctor`: check what keel needs to run, and say how to fix the rest.

use crate::{
    find_llama_server, load_cli_config, pick_local_model, probe_local_server,
    resolve_provider_settings,
};
use serde_json::Value;
use std::process::Command;
use std::time::Duration;

struct Report {
    problems: usize,
}

impl Report {
    fn ok(&self, what: &str, detail: &str) {
        println!("  ok    {what}: {detail}");
    }
    fn note(&self, what: &str, detail: &str) {
        println!("  note  {what}: {detail}");
    }
    fn problem(&mut self, what: &str, detail: &str, fix: &str) {
        self.problems += 1;
        println!("  FIX   {what}: {detail}\n        {fix}");
    }
}

/// Prints the report and returns how many problems it found.
pub fn run() -> usize {
    println!("keel {}\n", env!("CARGO_PKG_VERSION"));
    let mut r = Report { problems: 0 };
    check_folder(&mut r);
    check_model(&mut r);
    check_sandbox(&mut r);
    check_git(&mut r);
    check_desktop_copy(&r);
    match r.problems {
        0 => println!("\nEverything keel needs is in place."),
        1 => println!("\n1 thing to fix."),
        n => println!("\n{n} things to fix."),
    }
    r.problems
}

fn check_folder(r: &mut Report) {
    match crate::workspace_root(None) {
        Ok(root) => r.ok("folder", &root.display().to_string()),
        Err(_) => r.problem(
            "folder",
            "keel does not work on your whole home folder or disk",
            "Go to a project first: cd <project>",
        ),
    }
}

fn check_model(r: &mut Report) {
    let cfg = match load_cli_config() {
        Ok(cfg) => cfg,
        Err(e) => {
            return r.problem(
                "settings",
                &format!("{e:#}"),
                "Correct the file, or delete it to use the defaults.",
            )
        }
    };
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.trim().is_empty());
    let model = env("KEEL_MODEL").or(cfg.model);
    let url = env("KEEL_BASE_URL").or(cfg.base_url);
    let key = env("KEEL_API_KEY")
        .or_else(|| env("DEEPSEEK_API_KEY"))
        .or(cfg.api_key);

    if model.is_none() && url.is_none() && key.is_none() && probe_local_server(None).is_none() {
        // The same choice a real run makes when nothing is set up or running.
        let file = cfg.local_model.map(Into::into).or_else(pick_local_model);
        let server = cfg.llama_server.map(Into::into).or_else(find_llama_server);
        return match (file, server) {
            (Some(file), Some(_)) if file.is_file() => r.ok(
                "model",
                &format!("keel will start {} when needed", file.display()),
            ),
            (Some(file), Some(_)) => r.problem(
                "model",
                &format!("{} does not exist", file.display()),
                "Correct `local_model` in ~/.keel/config.json.",
            ),
            (None, _) => r.problem(
                "model",
                "no model server is running, and there is no model file keel can start",
                "Download a model in Keel Desktop, or start a server and set KEEL_BASE_URL.",
            ),
            (Some(_), None) => r.problem(
                "model",
                "there is a model file, but no llama-server to run it",
                "Install llama.cpp or Keel Desktop, or set `llama_server` in ~/.keel/config.json.",
            ),
        };
    }

    let chosen = model.is_some();
    match resolve_provider_settings(model, url, key.as_deref(), false) {
        Ok((model, url)) => check_server(r, &model, chosen, &url, key.as_deref()),
        Err(e) => r.problem("model", &format!("{e:#}"), "See `keel help --all`."),
    }
}

fn check_server(r: &mut Report, model: &str, chosen: bool, url: &str, key: Option<&str>) {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(5)))
        .build()
        .into();
    let mut request = agent.get(format!("{}/models", url.trim_end_matches('/')));
    if let Some(key) = key {
        request = request.header("Authorization", format!("Bearer {}", key.trim()));
    }
    let body =
        match request.call() {
            Ok(mut resp) => resp.body_mut().read_to_string().unwrap_or_default(),
            Err(ureq::Error::StatusCode(401 | 403)) => {
                return r.problem(
                    "model server",
                    &format!("{url} refused the API key"),
                    "Set the right key in KEEL_API_KEY or ~/.keel/config.json.",
                )
            }
            Err(ureq::Error::StatusCode(code)) => {
                return r.note(
                    "model server",
                    &format!("{url} answers, but does not list its models (HTTP {code})"),
                )
            }
            Err(e) => return r.problem(
                "model server",
                &format!("{url} does not answer ({e})"),
                "Start the server, or correct KEEL_BASE_URL or `base_url` in ~/.keel/config.json.",
            ),
        };
    let names = model_names(&body);
    if chosen && !names.is_empty() && !names.iter().any(|n| n == model) {
        return r.note(
            "model server",
            &format!(
                "{url} answers, but does not list {model}. It has: {}",
                names.join(", ")
            ),
        );
    }
    r.ok("model server", &format!("{model} at {url}"));
}

fn model_names(body: &str) -> Vec<String> {
    let value: Value = serde_json::from_str(body).unwrap_or_default();
    let list = value["data"].as_array().cloned().unwrap_or_default();
    list.iter()
        .filter_map(|m| m["id"].as_str().map(String::from))
        .collect()
}

fn check_sandbox(r: &mut Report) {
    let kind = keel_agent::sandbox::platform_sandbox_kind();
    if kind == "none" {
        return r.note(
            "sandbox",
            "not available here, so read commands before you allow them",
        );
    }
    // On Linux, really restrict a thread: an old kernel may lack Landlock.
    let works = !cfg!(target_os = "linux")
        || std::thread::spawn(|| {
            keel_agent::sandbox::SandboxPolicy::new("/tmp", true).restrict_current_thread()
        })
        .join()
        .is_ok_and(|result| result.is_ok());
    if works {
        r.ok("sandbox", kind);
    } else {
        r.problem(
            "sandbox",
            "this Linux kernel does not support Landlock, so shell commands will fail",
            "Update the kernel, or run keel with --no-sandbox.",
        );
    }
}

fn check_git(r: &mut Report) {
    match Command::new("git").arg("--version").output() {
        Ok(out) if out.status.success() => r.ok("git", String::from_utf8_lossy(&out.stdout).trim()),
        _ => r.problem(
            "git",
            "not found, so `keel undo` and checkpoints won't work",
            "Install git.",
        ),
    }
}

/// Desktop runs its own copy of keel when it has one, whatever is on PATH.
fn check_desktop_copy(r: &Report) {
    let Some(home) = std::env::var_os("HOME").map(std::path::PathBuf::from) else {
        return;
    };
    let data = if cfg!(target_os = "macos") {
        "Library/Application Support"
    } else {
        ".local/share"
    };
    let copy = home.join(data).join("keel-desktop/cli/keel");
    let Ok(out) = Command::new(&copy).arg("--version").output() else {
        return;
    };
    let theirs = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if theirs == concat!("keel ", env!("CARGO_PKG_VERSION")) {
        r.ok("Keel Desktop", "uses the same keel version");
    } else {
        r.note(
            "Keel Desktop",
            &format!("uses its own copy, {theirs}, at {}", copy.display()),
        );
    }
}
