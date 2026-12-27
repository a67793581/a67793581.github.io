/* ===========================================================
 * sw.js
 * ===========================================================
 * Copyright 2016 @huxpro
 * Licensed under Apache 2.0
 * Register service worker.
 *
 * Caching strategy:
 *   - HTML navigations: network-first, falling back to cache and then
 *     /offline.html, so pages are never served stale while online.
 *   - Same-origin static assets: stale-while-revalidate.
 *   - Old caches are removed whenever VERSION changes.
 * ========================================================== */

const VERSION = 'v2';
const PRECACHE = `carlo-blog-precache-${VERSION}`;
const RUNTIME = `carlo-blog-runtime-${VERSION}`;
const OFFLINE_URL = '/offline.html';
const HOSTNAME_WHITELIST = [
  self.location.hostname
];

// The Util Function to detect and polyfill req.mode="navigate"
const isNavigationReq = (req) => (
  req.mode === 'navigate' ||
  (req.method === 'GET' && (req.headers.get('accept') || '').includes('text/html'))
);

// The Util Function to detect if a req ends with a file extension
const endWithExtension = (req) => Boolean(new URL(req.url).pathname.match(/\.\w+$/));

// Redirect in SW manually fixed github pages arbitrary 404s on things?blah
// what we want:
//    repo?blah -> !(gh 404) -> sw 302 -> repo/?blah
//    .ext?blah -> !(sw 302 -> .ext/?blah -> gh 404) -> .ext?blah
const shouldRedirect = (req) => (
  isNavigationReq(req) &&
  new URL(req.url).pathname.slice(-1) !== '/' &&
  !endWithExtension(req)
);

// The Util Function to get redirect URL
const getRedirectUrl = (req) => {
  const url = new URL(req.url);
  url.pathname += '/';
  return url.href;
};

const putInCache = (cacheName, request, response) => {
  if (!response || response.status !== 200 || response.type !== 'basic') {
    return Promise.resolve();
  }
  return caches.open(cacheName).then((cache) => cache.put(request, response));
};

/**
 *  @Lifecycle Install
 *  Precache the offline fallback page.
 */
self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(PRECACHE)
      .then((cache) => cache.addAll([OFFLINE_URL]))
      .then(() => self.skipWaiting())
  );
});

/**
 *  @Lifecycle Activate
 *  Drop caches from older versions and take control of open pages.
 */
self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(
        keys
          .filter((key) => key !== PRECACHE && key !== RUNTIME)
          .map((key) => caches.delete(key))
      ))
      .then(() => self.clients.claim())
  );
});

/**
 *  @Functional Fetch
 *  Intercept same-origin GET requests.
 */
self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);
  if (HOSTNAME_WHITELIST.indexOf(url.hostname) === -1) return;
  if (url.pathname === '/sw.js') return;

  // Redirect pretty URLs missing their trailing slash
  if (shouldRedirect(req)) {
    event.respondWith(Response.redirect(getRedirectUrl(req), 302));
    return;
  }

  // Network-first for HTML navigations (never serve stale pages while online)
  if (isNavigationReq(req)) {
    event.respondWith(
      fetch(req, { cache: 'no-cache' })
        .then((response) => {
          event.waitUntil(putInCache(RUNTIME, req, response.clone()));
          return response;
        })
        .catch(() => caches.match(req)
          .then((cached) => cached || caches.match(OFFLINE_URL)))
    );
    return;
  }

  // Stale-while-revalidate for static assets
  event.respondWith(
    caches.match(req).then((cached) => {
      const fetched = fetch(req, { cache: 'no-cache' })
        .then((response) => {
          event.waitUntil(putInCache(RUNTIME, req, response.clone()));
          return response;
        })
        .catch(() => cached || Response.error());
      return cached || fetched;
    })
  );
});
