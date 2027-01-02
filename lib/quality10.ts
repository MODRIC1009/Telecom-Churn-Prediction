export function light10() {
  if (typeof window === "undefined") return false;
  return !!(
    document.documentElement.classList.contains("calm10") ||
    matchMedia("(prefers-reduced-motion:reduce)").matches ||
    ((navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? 8) <=
      2
  );
}
