/**
 * Data model of the prediction service (step A.5).
 * The tables are an in-memory copy of the API's stored batch results, refreshed on read,
 * so that OData query options ($filter, $orderby, $top, $skip, $count) work for SAP Analytics Cloud.
 */
namespace scm;

entity DelayScores {
  key record_id             : Integer;
      customer_zipcode      : Integer;
      order_year            : Integer;
      order_month           : Integer;
      order_week_day        : Integer;
      order_hour            : Integer;
      shipping_mode         : String(50);
      market                : String(50);
      order_region          : String(100);
      category_name         : String(100);
      department            : String(100);
      customer_segment      : String(50);
      payment_type          : String(20);
      delay_risk            : Double;
      delay_decision        : String(30);
      break_even_cost_ratio : Double;
      near_zone_boundary    : Boolean;
      top_factor_1          : String(200);
      top_factor_2          : String(200);
      top_factor_3          : String(200);
      explanation           : String(1000);
      r_low                 : Double;
      r_high                : Double;
      scored_at             : Timestamp;
}

entity DemandScores {
  key category_name             : String(100);
  key forecast_month            : String(7);
      predicted_demand          : Double;
      interval_low              : Double;
      interval_high             : Double;
      current_level             : Double;
      inventory_decision        : String(30);
      cost_ratio_s              : Double;
      stock_level               : Double;
      demand_level_contribution : Double;
      explanation               : String(1000);
      scored_at                 : Timestamp;
}