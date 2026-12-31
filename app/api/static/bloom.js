// The marigold: the sign of the assistant. Drawn from numbers, no picture file: the big one behind the greeting,
// and the small one that opens petal by petal while the assistant thinks. (icon.svg and bloom.svg are the small one, still.)
const SVG = "http://www.w3.org/2000/svg";
// from the outside in: petals, length, width, turn in degrees
const BIG = [[16, 48, 19, 0], [13, 39, 18, 11], [11, 30, 16, 4], [8, 21, 14, 20], [5, 12, 11, 8]];
const SMALL = [[8, 48, 27, 0], [6, 19, 20, 22.5]];
const round = (n) => Math.round(n * 100) / 100;

/** A petal from the middle (0, 0) upwards: narrow at the base, wide and notched at the end, like a marigold's. */
export function petal(length, width) {
  const at = (x, y) => `${round(x * width)} ${round(-y * length)}`;
  return `M0 0C${at(-0.3, 0.3)} ${at(-0.62, 0.66)} ${at(-0.5, 0.88)}Q${at(-0.4, 1.02)} ${at(-0.17, 0.955)}Q${at(0, 1.05)} ${at(0.17, 0.955)}`
    + `Q${at(0.4, 1.02)} ${at(0.5, 0.88)}C${at(0.62, 0.66)} ${at(0.3, 0.3)} 0 0Z`;
}

function add(parent, tag, attributes) {
  const el = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) el.setAttribute(name, value);
  parent.append(el);
  return el;
}

/** The same for the small flower: a plain round end, so that the petals stay apart at 20 pixels. */
export function plainPetal(length, width) {
  const at = (x, y) => `${round(x * width)} ${round(-y * length)}`;
  return `M0 0C${at(-0.34, 0.3)} ${at(-0.56, 0.6)} ${at(-0.5, 0.78)}C${at(-0.44, 1.07)} ${at(0.44, 1.07)} ${at(0.5, 0.78)}C${at(0.56, 0.6)} ${at(0.34, 0.3)} 0 0Z`;
}

/** `size`: "big" or "small". Every petal knows its place (--i) and its ring (--ring), so style.css can move them in turn. */
export function bloom(size = "small") {
  const [rings, shape] = size === "big" ? [BIG, petal] : [SMALL, plainPetal];
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", "-50 -50 100 100");
  svg.setAttribute("class", `bloom ${size}`);
  svg.setAttribute("aria-hidden", "true");
  rings.forEach(([count, length, width, turn], ring) => {
    for (let i = 0; i < count; i += 1) {
      const place = add(svg, "g", { transform: `rotate(${round(turn + (i * 360) / count)})` });
      const leaf = add(place, "path", { d: shape(length, width), class: "petal", "data-ring": ring });
      leaf.style.setProperty("--i", i);
      leaf.style.setProperty("--ring", ring);
    }
  });
  return svg;
}
