/**
 * Prediction service (step A.5).
 * Exposes the batch results of the Supply Chain Decision Support API as OData for SAP Analytics Cloud.
 * Two entities, because late delivery and demand have different grains:
 *   DelayScores  – one row per scored order line
 *   DemandScores – one row per category and forecast month
 */
using scm from '../db/schema';

service PredictionService {
  @readonly entity DelayScores  as projection on scm.DelayScores;
  @readonly entity DemandScores as projection on scm.DemandScores;
}