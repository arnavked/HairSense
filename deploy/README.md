# Deployment Notes

This directory holds a minimal HTTPS reverse-proxy setup. It is a starting point,
not a turnkey production deployment.

## Managed container hosts

The repository includes a `render.yaml` blueprint for [Render](https://render.com):

1. Push the repository to GitHub.
2. In Render, choose **New → Blueprint** and select the repository.
3. Apply the blueprint. Render builds the Dockerfile, provisions a free Key Value
   instance, sets `HAIRSENSE_REDIS_URL`, and exposes the app over HTTPS.

The image reads `PORT`, so the same Dockerfile works locally and on hosts that
assign a port. Set `WEB_CONCURRENCY` above 1 only when `HAIRSENSE_REDIS_URL` is
set and the instance has enough memory for one copy of the CV models per worker.
Free Render web services sleep after inactivity; the first request after a pause
pays a cold-start cost while MediaPipe and ONNX Runtime initialize. The 512 MB
free instance may be too small for CV inference, so use a paid instance with at
least 2 GB of memory for production traffic.

Vercel is not suitable for this workload: its default 4.5 MB request-body limit is
smaller than the app's 10 MB photo limit, serverless functions have bundle/startup
constraints that conflict with MediaPipe/ONNX Runtime, and there is no long-lived
container to keep models warm. A container host (Render, Fly.io, Railway, or a VPS)
is a better fit.

## What is included

- `../docker-compose.yml` builds the app image and runs it behind nginx.
- `nginx.conf` terminates TLS, redirects HTTP to HTTPS, applies security headers,
  caps upload size at 12 MB, and forwards requests to the app over the internal
  network.
- The app service is only exposed inside the compose network; only nginx publishes
  ports 80 and 443.
- `HAIRSENSE_TRUST_PROXY=1` is set for the app because the only direct client is
  nginx. Do not enable it when the app is reachable directly.

## Before the first run

1. Point a DNS `A`/`AAAA` record at the host and replace every `example.com` in
   `deploy/nginx.conf` with your domain.
2. Obtain certificates. With certbot:

   ```bash
   sudo certbot certonly --standalone -d example.com
   ```

   Then copy `fullchain.pem` and `privkey.pem` into `deploy/certs/` (ignored by
   git) or mount the host's `/etc/letsencrypt/live/<domain>/` directory there.

3. Create a `.env` next to `docker-compose.yml` with at least:

   ```dotenv
   HAIRSENSE_ALLOWED_ORIGINS=https://example.com
   ```

   Add the optional `HAIRSENSE_LLM_*` variables only if you have reviewed the
   provider's retention policy. See the security document and `.env.example`.

4. Validate the compose file and start the services:

   ```bash
   docker compose config
   docker compose up -d --build
   ```

5. Check the deployment:

   ```bash
   curl https://example.com/health
   curl -I http://example.com        # expect a 301 redirect
   python scripts/smoke_test_deployment.py https://example.com --check-http-redirect
   ```

   `/health` reports the active `explanation_mode` (`template` or `llm`).

## Operational limits

- The bundled compose stack includes Redis and sets `HAIRSENSE_REDIS_URL`, so
  multiple app replicas share one rate-limit quota. Without Redis the limiter is
  in memory and per process. If Redis is unreachable the app logs a warning and
  falls back to the in-process limiter rather than failing requests.
- The app processes each uploaded photo for the request and does not retain it.
  Large uploads may briefly use a temporary spool file; the host and any proxy may
  also keep access logs. Review retention with the operator.
- Model quality is still exploratory; a successful deployment does not mean the
  face-shape predictions are validated on real photos.
- This setup does not include certificate renewal, backups, monitoring, or WAF.
  Add those before public production use.
