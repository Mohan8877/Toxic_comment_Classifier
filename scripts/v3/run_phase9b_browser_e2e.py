"""Phase 9B headless Chrome browser E2E, 7-viewport responsive check, and screenshots."""

from __future__ import annotations

import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
SCREENSHOT_DIR = ROOT / "reports" / "v3" / "phase9b" / "screenshots"
REPORT_PATH = ROOT / "reports" / "v3" / "phase9b" / "browser_e2e_phase9b.json"


def run_e2e(base_url: str = "http://127.0.0.1:5174") -> dict:
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    console_errors: list[str] = []
    http_5xx: list[str] = []
    steps_log: list[dict] = []

    def record(name: str, passed: bool, detail: str = "") -> None:
        steps_log.append({"step": name, "passed": passed, "detail": detail})
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()

        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("response", lambda resp: http_5xx.append(f"{resp.status} {resp.url}") if resp.status >= 500 else None)

        # 1. Landing & Single Comment preserved
        page.goto(base_url, wait_until="networkidle")
        page.get_by_role("button", name="Get Started").click()
        page.get_by_role("link", name="Single Comment").wait_for(timeout=10000)
        page.get_by_role("link", name="Single Comment").click()
        page.wait_for_load_state("networkidle")
        page.locator("textarea").first.fill("Thank you for this helpful tutorial!")
        page.get_by_role("button", name="Analyze Comment").click()
        page.get_by_text("NON-TOXIC COMMENT").wait_for(timeout=15000)
        record("single_comment_preserved", True, "DistilBERT single-comment NON-TOXIC")

        # 2. Updated Multilingual Page & Model Ready State
        page.get_by_role("link", name="Multilingual").click()
        page.wait_for_load_state("networkidle")
        page.get_by_text("Multilingual Model Ready").wait_for(timeout=15000)
        content = page.content()
        ui_ok = (
            "Multilingual Comment Analysis" in content
            and "Analyze comments directly in multiple languages using our fine-tuned XLM-RoBERTa model." in content
            and "XLM-RoBERTa · Direct multilingual classification" in content
            and "Comment Language" in content
            and "Telugu (తెలుగు)" in content
            and "Hindi (हिन्दी)" in content
            and "Unverified Zero-Shot Languages" in content
            and "MyMemory" not in content
            and "TTL Translation" not in content
        )
        page.screenshot(path=str(SCREENSHOT_DIR / "01_updated_multilingual_page.png"))
        page.screenshot(path=str(SCREENSHOT_DIR / "02_model_ready_state.png"))
        record("updated_multilingual_ui_and_ready", ui_ok, "New header, Model Ready card, Unicode dropdown, zero MyMemory/TTL")

        # 3. Diverse real-world predictions
        cases = [
            ("te_pos_auto", "", "మీ వీడియో చాలా బాగుంది, చాలా ఉపయోగకరమైన సమాచారం అందించారు!", "NON-TOXIC COMMENT", "03_nontoxic_result.png"),
            ("te_abusive_manual", "te", "నువ్వు ఒక పెద్ద వెధవవి, నీకు ఏమీ తెలియదు.", None, None),
            ("te_roman_toxic", "", "Nuvvu oka pedda waste fellow vi, chetta video.", "TOXIC CONTENT DETECTED", "04_toxic_result.png"),
            ("hi_toxic", "hi", "तू एक नंबर का बेवकूफ है।", "TOXIC CONTENT DETECTED", None),
            ("hin_toxic", "", "Tu ek number ka gadha aur bewakoof hai.", "TOXIC CONTENT DETECTED", None),
            ("ta_pos", "ta", "மிகவும் அருமையான காணொளி, நன்றி!", "NON-TOXIC COMMENT", None),
            ("kn_pos", "kn", "ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ, ಒಳ್ಳೆಯ ಮಾಹಿತಿ ನೀಡಿದ್ದೀರಿ.", "NON-TOXIC COMMENT", None),
            ("ml_pos", "ml", "വളരെ നല്ല വീഡിയോ, നന്ദി!", "NON-TOXIC COMMENT", None),
            ("bn_pos", "bn", "খুব সুন্দর ভিডিও হয়েছে, অনেক ধন্যবাদ!", "NON-TOXIC COMMENT", None),
            ("en_pos", "en", "Clean architecture and very helpful explanation!", "NON-TOXIC COMMENT", None),
            ("mixed_en_te", "", "Shut up ra vedhava, waste of time", "TOXIC CONTENT DETECTED", None),
            ("emoji_only", "", "🔥🔥🔥", "NON-TOXIC COMMENT", None),
            ("special_repeated", "", "hellooooo!!!! ??? @user https://example.com", "NON-TOXIC COMMENT", None),
            ("long_truncated", "en", "Great explanation! " * 120, "NON-TOXIC COMMENT", None),
        ]

        for cname, lang_val, txt, expected_verdict, shot in cases:
            page.select_option("#ttl-lang-select", lang_val)
            page.fill("#ttl-comment-input", txt)
            with page.expect_response(lambda r: "/predict/multilingual" in r.url and r.request.method == "POST", timeout=25000) as rinfo:
                page.get_by_role("button", name="Analyze Multilingual Comment").click()
            resp = rinfo.value
            data = resp.json()
            assert resp.status == 200
            assert data["translation_performed"] is False
            assert data["translated_comment"] is None
            assert data["translation_provider"] == "none"
            assert data["translation_status"] == "not_required"
            assert data["model_version"] == "classify_v3_xlmr"
            page.get_by_text("Direct Native Inference", exact=True).wait_for(timeout=10000)
            page.wait_for_timeout(150)
            dom = page.content()
            no_trans_dom = "Translated English Input" not in dom and "MyMemory" not in dom
            verdict_ok = True if expected_verdict is None else (expected_verdict in dom)
            if cname == "long_truncated":
                assert "truncated" in dom.lower()
            if shot:
                page.screenshot(path=str(SCREENSHOT_DIR / shot))
            if cname == "te_roman_toxic":
                page.get_by_role("button", name="Prediction Details").click()
                page.wait_for_timeout(200)
                page.screenshot(path=str(SCREENSHOT_DIR / "05_expanded_category_details.png"))
                page.get_by_role("button", name="Hide Details").click()
            record(f"predict_{cname}", no_trans_dom and verdict_ok, f"score={data['toxicity_score']:.3f}, is_toxic={data['is_toxic']}")

        # Clear button & empty input
        page.get_by_role("button", name="Clear").click()
        disabled = page.get_by_role("button", name="Analyze Multilingual Comment").is_disabled()
        record("clear_and_empty_disabled", disabled, f"disabled={disabled}")

        # 4. Model Unavailable State screenshot
        page.route("**/health/translations", lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps({
                "status": "unavailable",
                "provider": "CLASSiFY XLM-RoBERTa",
                "configured": True,
                "reachable": False,
                "supported_languages": [],
                "mode": "v3_native_service",
                "v3_enabled": True,
                "model_id": "classify_v3_xlmr",
            }),
        ))
        page.goto(f"{base_url}/multilingual", wait_until="networkidle")
        page.get_by_text("Multilingual Model Temporarily Unavailable").wait_for(timeout=10000)
        page.screenshot(path=str(SCREENSHOT_DIR / "06_model_unavailable_state.png"))
        page.unroute("**/health/translations")
        record("model_unavailable_state", True, "Rendered Temporarily Unavailable alert")

        # 5. All 7 viewports responsive check
        viewports = [
            (1920, 1080),
            (1366, 768),
            (1024, 768),
            (768, 1024),
            (390, 844),
            (375, 812),
            (360, 800),
        ]
        for w, h in viewports:
            page.set_viewport_size({"width": w, "height": h})
            page.goto(f"{base_url}/multilingual", wait_until="networkidle")
            overflow = page.evaluate("document.documentElement.scrollWidth > window.innerWidth + 2")
            if (w, h) == (375, 812):
                page.screenshot(path=str(SCREENSHOT_DIR / "07_mobile_layout_375x812.png"))
            record(f"viewport_{w}x{h}", not overflow, f"horizontal_overflow={overflow}")

        browser.close()

    summary = {
        "total_steps": len(steps_log),
        "passed_steps": sum(1 for s in steps_log if s["passed"]),
        "console_errors": console_errors,
        "http_5xx": http_5xx,
        "steps": steps_log,
    }
    REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Phase 9B Browser E2E: {summary['passed_steps']}/{summary['total_steps']} passed, console_errors={len(console_errors)}, http_5xx={len(http_5xx)}")
    return summary


if __name__ == "__main__":
    run_e2e()
