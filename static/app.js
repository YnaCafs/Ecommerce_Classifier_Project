const $ = (selector) => document.querySelector(selector);
const textarea = $("#text");
const result = $("#result");
const button = $("#submit");
const idle = "Your result will show here.";

function show(message, category) {
    result.textContent = message;
    if (category) {
        const strong = document.createElement("strong");
        strong.textContent = category;
        result.append(strong);
    }
    document.querySelectorAll(".categories li").forEach((tile) =>
        tile.classList.toggle("active", tile.dataset.category === category));
}

function changed() {
    const words = textarea.value.trim().split(/\s+/).filter(Boolean).length;
    $("#count").textContent = `${words} ${words === 1 ? "word" : "words"}`;
    result.className = "";
    show(idle);
}

textarea.addEventListener("input", changed);
textarea.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("#form").requestSubmit();
});
document.querySelectorAll(".example").forEach((chip) => chip.addEventListener("click", () => {
    textarea.value = chip.dataset.text;
    changed();
}));
document.querySelectorAll(".word").forEach((chip) => chip.addEventListener("click", () => {
    textarea.value = `${textarea.value.trim()} ${chip.dataset.word}`.trim();
    changed();
}));
$("#clear").addEventListener("click", () => {
    textarea.value = "";
    changed();
    textarea.focus();
});

$("#form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (button.disabled) return;
    result.className = "";
    show("Classifying…");
    button.disabled = true;
    try {
        const response = await fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text: textarea.value }),
        });
        const data = await response.json();
        if (!response.ok) {
            result.className = "error";
            show(data.error);
            return;
        }
        show("Predicted category", data.category);
        if (data.needs_review) {
            const note = document.createElement("small");
            note.textContent = "Not very sure. Please double-check.";
            result.append(note);
        }
    } catch {
        result.className = "error";
        show("Could not reach the server. Check that app.py is running.");
    } finally {
        button.disabled = false;
    }
});
