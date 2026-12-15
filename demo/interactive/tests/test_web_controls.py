"""Exercise the real web bundle with recorded API shapes and no robot connections."""

from pathlib import Path

import pytest


def test_interactive_requires_displayed_frame_and_verified_outcome():
    api = pytest.importorskip("playwright.sync_api")
    web = Path(__file__).resolve().parents[1] / "web"
    state = {
        "scene": "kitchen", "task": 0, "frame_id": 1, "phase": "ready", "can_place": True,
        "plan": {"id": "plan-1", "waypoints": 2}, "run_id": "test-run",
        "result": {"planner_success": True}, "message": "Ready",
    }
    catalog = {
        "scenes": [{"id": "kitchen", "targets": [{"id": 0, "model": "cube"}]}],
        "methods": [{"id": "planner", "label": "Planner"}],
        "detectors": [{"id": x, "label": x} for x in ["graspnet", "contactdiffusion"]],
        "defaults": {"method": "planner", "detector": "graspnet"},
    }
    health = {"capabilities": {
        "scheduler": {"ready": True},
        "detector": {"backends": {"graspnet": {"ready": True},
                                  "contactdiffusion": {"ready": False, "reason": "Missing weights"}}},
    }}
    posts = []

    def reply(route):
        path = route.request.url.split("fixture.invalid", 1)[1]
        if route.request.method == "POST":
            posts.append((path, route.request.post_data_json))
            return route.fulfill(json={})
        if path == "/":
            return route.fulfill(path=web / "index.html")
        if path == "/assets/app.js":
            return route.fulfill(path=web / "app.js")
        if path == "/api/frame/1.jpg":
            return route.fulfill(content_type="image/svg+xml", body='<svg xmlns="http://www.w3.org/2000/svg"/>')
        if path == "/api/frame/2.jpg":
            return route.abort()
        if path.startswith("/assets/"):
            return route.fulfill(content_type="text/css", body="")
        return route.fulfill(json={"/api/catalog": catalog, "/api/state": state, "/api/remote-health": health}[path])

    with api.sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        page.set_default_timeout(4000)
        page.route("**/*", reply)
        page.goto("https://fixture.invalid/")
        api.expect(page.locator("#submit")).to_be_enabled()
        api.expect(page.locator("#result-status")).to_have_text("Unverified")
        api.expect(page.locator("#result-details")).to_contain_text("test-run")
        page.select_option("#detector", "contactdiffusion")
        api.expect(page.locator("#submit")).to_be_disabled()
        api.expect(page.locator("#prerequisite")).to_have_text("Missing weights")
        page.select_option("#detector", "graspnet")
        page.click("#execute")
        assert posts == [("/api/execute", {"frame_id": 1, "plan_id": "plan-1"})]
        state["frame_id"] = 2
        api.expect(page.locator("#placeholder")).to_have_text("Preview unavailable. Retrying…")
        for name in ("submit", "execute", "reset"):
            api.expect(page.locator("#" + name)).to_be_disabled()
        assert len(posts) == 1
        browser.close()
