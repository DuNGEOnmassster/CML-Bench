// Serve only the Atlas public build. Browser credentials and URL queries stay on this Site.
const ORIGIN = "https://cml-literary-atlas-temp.vercel.app";
const asset = /^\/assets\/index-[A-Za-z0-9_-]+\.(?:js|css)(?:\.map)?$/;
const catalog = /^\/data\/catalog\/(?:manifest\.json|(?:catalog|edition)-[a-f0-9]{20}\.bin|provenance-[a-f0-9]{20}\.json)$/;

export default {
  async fetch(request) {
    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response(null, {status: 405, headers: {Allow: "GET, HEAD"}});
    }
    const path = new URL(request.url).pathname;
    if (path === "/api/health") {
      return new Response(request.method === "HEAD" ? null : '{"catalog":"static"}',
        {headers: {"Content-Type": "application/json", "Cache-Control": "no-store"}});
    }
    if (path !== "/" && path !== "/index.html" && !asset.test(path) && !catalog.test(path)) {
      return new Response(null, {status: 404});
    }
    const url = new URL(path, ORIGIN);
    let upstream;
    try {
      upstream = await fetch(url, {method: request.method, headers: {"Accept-Encoding": "identity"}, redirect: "manual"});
    } catch {
      return new Response("阅读资料暂时无法加载，请稍后重试。", {status: 502});
    }
    if (!upstream.ok) {
      return new Response(null, {status: upstream.status === 404 ? 404 : 502});
    }
    const headers = new Headers();
    for (const name of ["Content-Type", "ETag", "Last-Modified"]) {
      if (upstream.headers.has(name)) headers.set(name, upstream.headers.get(name));
    }
    headers.set("Cache-Control", path === "/" || path.endsWith("index.html") || path.endsWith("manifest.json")
      ? "public, max-age=0, must-revalidate" : "public, max-age=86400, immutable");
    headers.set("X-Content-Type-Options", "nosniff");
    return new Response(request.method === "HEAD" ? null : upstream.body, {headers});
  },
};
