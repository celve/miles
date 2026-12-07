// (text) => the characters of text that render as a missing glyph, compared on a canvas against
// codepoints no font covers; valid where Chromium draws .notdef for every uncovered character
// (Linux), not on macOS, whose LastResort font draws a different symbol per Unicode block.
(text) => {
  const size = 48;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size * 2;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const family = getComputedStyle(document.body).fontFamily;
  const render = (ch) => {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.font = `${size}px ${family}`;
    ctx.textBaseline = "top";
    ctx.fillStyle = "#000";
    ctx.fillText(ch, 4, 4);
    return ctx.getImageData(0, 0, canvas.width, canvas.height).data.join(",");
  };
  const blank = (() => { ctx.clearRect(0, 0, canvas.width, canvas.height); return ctx.getImageData(0, 0, canvas.width, canvas.height).data.join(","); })();
  const missing = new Set([blank, render("\u{10FFFD}"), render("\u{E000}")]);
  return [...new Set([...text].filter((ch) => ch.trim() && ch !== "️"))].filter((ch) => missing.has(render(ch)));
}
