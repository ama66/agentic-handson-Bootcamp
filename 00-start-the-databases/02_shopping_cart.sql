-- Shopping-cart table: DDL is scripts/sql/shopping_cart_table.sql (FEB 10 Video 1), plus a few FAKE demo rows.
DROP TABLE IF EXISTS shopping_carts.shopping_cart_items CASCADE;
\i /seed/shopping_cart_table.sql

-- the week-6 notebooks use user_id "123", cart_id "456"
INSERT INTO shopping_carts.shopping_cart_items (user_id, shopping_cart_id, product_id, price, quantity, currency, product_image_url) VALUES
    ('123', '456', 'B09WCL37Z4', 24.99, 1, 'USD', 'https://m.media-amazon.com/images/I/placeholder-1.jpg'),
    ('123', '456', 'B0BMXG42VN', 39.99, 2, 'USD', 'https://m.media-amazon.com/images/I/placeholder-2.jpg');
