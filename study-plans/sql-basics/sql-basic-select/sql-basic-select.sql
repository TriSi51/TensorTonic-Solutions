-- Returns: name, category, inventory_value.
SELECT pd.product_name as name , pd.category as category,  pd.unit_price * pd.units_in_stock as inventory_value
FROM products as pd