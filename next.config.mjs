export default {
  basePath: process.env.GULF_PAGES === "1" ? "/Telecom-Churn-Prediction" : "",
  ...(process.env.GULF_PAGES === "1" ? { distDir: ".tmp/pages" } : {}),
  output: "export",
  devIndicators: false,
  poweredByHeader: false,
};
