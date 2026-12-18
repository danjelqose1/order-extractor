const platformAppearance = (() => {
  const storageKey = "loe.appearance.v1";
  const systemDark = window.matchMedia("(prefers-color-scheme: dark)");
  const themeColor = document.querySelector('meta[name="theme-color"]');
  let preference = "system";

  try {
    const saved = localStorage.getItem(storageKey);
    if (saved === "light" || saved === "dark") preference = saved;
  } catch {
    // The theme can still be changed for this page when storage is unavailable.
  }

  function apply() {
    const dark = preference === "system" ? systemDark.matches : preference === "dark";
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    themeColor.content = dark ? "#11141a" : "#edf1f7";
  }

  apply();
  systemDark.addEventListener("change", apply);

  return {
    bind(select) {
      select.value = preference;
      select.addEventListener("change", () => {
        preference = select.value;
        apply();
        try {
          localStorage.setItem(storageKey, preference);
        } catch {
          // Keep the selection active for this page.
        }
      });
    },
  };
})();
