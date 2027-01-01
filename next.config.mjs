export default {
  output: "export",
  devIndicators: false,
  poweredByHeader: false,
  webpack(config, { webpack, isServer }) {
    // Browser slide export embeds the local chart; Node file and URL loaders are unused.
    if (!isServer)
      config.plugins.push(
        new webpack.IgnorePlugin({
          resourceRegExp: /^node:(fs|https)$/,
          contextRegExp: /pptxgenjs/,
        }),
      );
    return config;
  },
};
