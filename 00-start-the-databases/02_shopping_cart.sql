-- Shopping-cart table (design: sql/shopping_cart_table.sql) plus 2 demo rows with real products.
DROP TABLE IF EXISTS shopping_carts.shopping_cart_items CASCADE;
\i /seed/shopping_cart_table.sql

-- the bootcamp notebooks use user_id "123", cart_id "456"
INSERT INTO shopping_carts.shopping_cart_items (user_id, shopping_cart_id, product_id, price, quantity, currency, product_image_url) VALUES
    ('123', '456', 'B09QGN5YT6', 13.99, 1, 'USD', 'https://m.media-amazon.com/images/I/213QyZBADwL._AC_.jpg'),
    ('123', '456', 'B0C747Q3K1', 25.99, 2, 'USD', 'https://m.media-amazon.com/images/I/310RF+dAi7L._AC_.jpg');
