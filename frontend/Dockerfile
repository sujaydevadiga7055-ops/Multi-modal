FROM node:24-bookworm-slim AS build
WORKDIR /app
COPY package*.json ./
RUN --mount=type=secret,id=build_ca \
    if [ -f /run/secrets/build_ca ]; then export NODE_EXTRA_CA_CERTS=/run/secrets/build_ca; fi; \
    npm ci
COPY . .
ARG DEEPSHIELD_API=http://backend:8010
ENV DEEPSHIELD_API=$DEEPSHIELD_API NEXT_TELEMETRY_DISABLED=1
RUN npm run build

FROM node:24-bookworm-slim
WORKDIR /app
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1 DEEPSHIELD_API=http://backend:8010
COPY --from=build --chown=node:node /app /app
USER node
CMD ["npm", "start", "--", "--hostname", "0.0.0.0"]
