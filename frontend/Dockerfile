# syntax=docker/dockerfile:1.7
FROM node:22-slim AS build
WORKDIR /srv/web
COPY package.json package-lock.json ./
RUN --mount=type=secret,id=ca,required=false sh -c 'if [ -s /run/secrets/ca ]; then export NODE_EXTRA_CA_CERTS=/run/secrets/ca; fi; npm ci'
COPY . .
ARG NEXUS_API_ORIGIN=http://api:8000
ENV NEXUS_API_ORIGIN=$NEXUS_API_ORIGIN
RUN npx next build

FROM node:22-slim
WORKDIR /srv/web
ENV NODE_ENV=production PORT=3000 HOSTNAME=0.0.0.0
COPY --from=build /srv/web/.next/standalone ./
COPY --from=build /srv/web/.next/static ./.next/static
COPY --from=build /srv/web/public ./public
EXPOSE 3000
CMD ["node", "server.js"]
