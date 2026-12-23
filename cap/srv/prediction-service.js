const cds = require('@sap/cds')

/**
 * Prediction service handlers (step A.5).
 * Before each READ, the in-memory tables are refreshed from the FastAPI service (at most every REFRESH_SECONDS),
 * then CAP's generic handler answers the request from the tables, with full OData query support.
 * FASTAPI_BASE_URL: the API address (default: the local development server).
 */
module.exports = cds.service.impl(async function () {
  const { DelayScores, DemandScores } = this.entities
  const FASTAPI_BASE_URL = process.env.FASTAPI_BASE_URL || 'http://127.0.0.1:8000'
  const REFRESH_SECONDS = Number(process.env.REFRESH_SECONDS || 30)
  const db = await cds.connect.to('db')
  const lastRefresh = {}

  // Fetch stored results from the API; 404 means nothing has been scored yet
  async function fetchRows (path) {
    const response = await fetch(`${FASTAPI_BASE_URL}${path}`)
    if (response.status === 404) return []
    if (!response.ok) throw new Error(`${path} returned ${response.status} ${response.statusText}`)
    const data = await response.json()
    if (!Array.isArray(data)) throw new Error(`${path} did not return a list`)
    return data
  }

  // Keep only the fields declared in the table
  function project (table, row) {
    const out = {}
    for (const name of Object.keys(table.elements)) out[name] = row[name] ?? null
    return out
  }

  // Replace the table content with the API's current results (inside one transaction)
  async function refresh (tableName, path) {
    const now = Date.now()
    if (lastRefresh[tableName] && now - lastRefresh[tableName] < REFRESH_SECONDS * 1000) return
    const table = cds.entities('scm')[tableName]
    const rows = (await fetchRows(path)).map(row => project(table, row))
    await db.tx(async tx => {
      await tx.run(DELETE.from(table))
      if (rows.length) await tx.run(INSERT.into(table).entries(rows))
    })
    lastRefresh[tableName] = now
    console.log(`refreshed ${tableName}: ${rows.length} rows from ${path}`)
  }

  function register (entity, tableName, path) {
    this.before('READ', entity, async (req) => {
      try {
        await refresh(tableName, path)
      } catch (err) {
        console.error(`refresh ${tableName} failed:`, err)
        return req.error(502, `Could not fetch ${path} from the prediction API: ${err.message}`)
      }
    })
  }

  register.call(this, DelayScores, 'DelayScores', '/scored-results/delay')
  register.call(this, DemandScores, 'DemandScores', '/scored-results/demand')
})