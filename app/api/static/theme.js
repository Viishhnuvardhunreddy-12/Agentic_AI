// Before the page is drawn: light or dark, and whether the sidebar stands beside the page or opens over it.
// A file of its own, loaded first: inline script is forbidden on this page, and app.js runs too late (it would flash).
(() => {
  const root = document.documentElement;
  const narrow = matchMedia("(max-width: 56rem)");
  const apply = () => {
    const theme = localStorage.getItem("theme");
    if (theme === "light" || theme === "dark") root.dataset.theme = theme;
    else delete root.dataset.theme;  // like the laptop
    root.dataset.cover = narrow.matches || localStorage.getItem("cover") === "folded" ? "over" : "beside";
  };
  narrow.addEventListener("change", apply);
  addEventListener("look", apply);  // sent by app.js after a change
  apply();
})();
