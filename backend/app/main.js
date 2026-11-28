"use strict";

const {createServer} = require("node:http");
const {createHandler} = require("./api/http");

function start({host = "127.0.0.1", port = 8765} = {}) {
  const server = createServer({requestTimeout: 30_000, headersTimeout: 10_000},
    createHandler({loopbackOnly: host === "127.0.0.1" || host === "::1" || host === "localhost"}));
  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, host, () => {
      server.removeListener("error", reject);
      resolve(server);
    });
  });
}

if (require.main === module) {
  const host = process.env.WECG_HOST || "127.0.0.1";
  const port = Number(process.env.WECG_PORT || 8765);
  start({host, port}).then(server => {
    console.log(`WECG-LT listening on http://${host.includes(":") ? `[${host}]` : host}:${server.address().port}`);
    for (const signal of ["SIGINT", "SIGTERM"]) process.on(signal, () => server.close());
  }).catch(error => {
    console.error("Cannot start WECG-LT", error.code || error.message);
    process.exitCode = 1;
  });
}

module.exports = {start};
