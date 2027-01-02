FROM node:24-bookworm-slim AS build
WORKDIR /site
ENV NEXT_TELEMETRY_DISABLED=1
COPY package*.json ./
RUN npm ci
COPY scripts scripts
COPY data/tariff-review.json data/tariff-review.json
COPY public public
COPY app app
COPY lib lib
COPY next.config.mjs tsconfig.json ./
RUN npm run build
FROM nginx:alpine
COPY --from=build /site/out/ /usr/share/nginx/html/
