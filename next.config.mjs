export default {
  output: "export",
  devIndicators: false,
  poweredByHeader: false,
  webpack(config, { webpack, isServer }) {
    // The Web UI only reads local workbooks. Omit Node storage adapters during prerendering.
    config.resolve.alias["exceljs$"] = "exceljs/dist/exceljs.min.js";
    // Browser slide export embeds the local chart; Node file and URL loaders are unused.
    if (!isServer)
      config.plugins.push(
        new webpack.IgnorePlugin({
          resourceRegExp: /^node:(fs|https)$/,
          contextRegExp: /pptxgenjs/,
        }),
      );
    config.resolve.alias["@duckdb/duckdb-wasm$"] = "@duckdb/duckdb-wasm/dist/duckdb-browser";
    return config;
  },
};
