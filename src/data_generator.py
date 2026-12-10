"""Synthetic DataCo-compatible Supply Chain Dataset Generator."""

from pathlib import Path
import numpy as np
import pandas as pd

REGIONS_BY_MARKET = {
    "LATAM": ["South America", "Central America", "Caribbean"],
    "Europe": ["Western Europe", "Northern Europe", "Southern Europe", "Eastern Europe"],
    "Pacific Asia": ["Southeast Asia", "Eastern Asia", "South Asia", "Oceania"],
    "USCA": ["West of USA", "East of USA", "US Center", "Canada"],
    "Africa": ["North Africa", "West Africa", "East Africa", "Southern Africa"],
}

COUNTRIES_BY_REGION = {
    "South America": ("Brazil", "Sao Paulo", "SP"),
    "Central America": ("Mexico", "Mexico City", "CDMX"),
    "Caribbean": ("Dominican Republic", "Santo Domingo", "SDQ"),
    "Western Europe": ("Germany", "Hamburg", "HH"),
    "Northern Europe": ("United Kingdom", "London", "LND"),
    "Southern Europe": ("Spain", "Madrid", "MD"),
    "Eastern Europe": ("Poland", "Warsaw", "MZ"),
    "Southeast Asia": ("Singapore", "Singapore", "SG"),
    "Eastern Asia": ("China", "Shanghai", "SH"),
    "South Asia": ("India", "Mumbai", "MH"),
    "Oceania": ("Australia", "Sydney", "NSW"),
    "West of USA": ("United States", "Los Angeles", "CA"),
    "East of USA": ("United States", "New York", "NY"),
    "US Center": ("United States", "Chicago", "IL"),
    "Canada": ("Canada", "Toronto", "ON"),
    "North Africa": ("Egypt", "Cairo", "C"),
    "West Africa": ("Nigeria", "Lagos", "LA"),
    "East Africa": ("Kenya", "Nairobi", "NBO"),
    "Southern Africa": ("South Africa", "Johannesburg", "GP"),
}

SHIPPING_MODES = ["Standard Class", "Second Class", "First Class", "Same Day"]
SCHEDULED_DAYS_MAP = {"Standard Class": 4, "Second Class": 2, "First Class": 1, "Same Day": 0}
PAYMENT_TYPES = ["DEBIT", "TRANSFER", "PAYMENT", "CASH"]
CUSTOMER_SEGMENTS = ["Consumer", "Corporate", "Home Office"]
CATEGORIES = [
    (17, "Cleats", 2, "Fitness"),
    (18, "Men's Footwear", 2, "Apparel"),
    (24, "Women's Apparel", 3, "Apparel"),
    (29, "Shop By Sport", 4, "Golf"),
    (43, "Camping & Hiking", 5, "Outdoors"),
    (45, "Fishing", 5, "Outdoors"),
    (48, "Water Sports", 6, "Fan Shop"),
    (9, "Cardio Equipment", 2, "Fitness"),
]
ORDER_STATUSES = ["COMPLETE", "PENDING", "CLOSED", "PENDING_PAYMENT", "PROCESSING", "ON_HOLD"]


def generate_supply_chain_dataset(output_path: Path, n_samples: int = 15000, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic DataCo-schema supply chain dataset and save to CSV."""
    rng = np.random.default_rng(seed)
    markets = rng.choice(list(REGIONS_BY_MARKET.keys()), size=n_samples, p=[0.26, 0.25, 0.24, 0.16, 0.09])
    order_regions = [rng.choice(REGIONS_BY_MARKET[m]) for m in markets]
    order_countries, order_cities, order_states = zip(*[COUNTRIES_BY_REGION[r] for r in order_regions])
    shipping_modes = rng.choice(SHIPPING_MODES, size=n_samples, p=[0.58, 0.20, 0.16, 0.06])
    scheduled_days = np.array([SCHEDULED_DAYS_MAP[m] for m in shipping_modes])
    payment_types = rng.choice(PAYMENT_TYPES, size=n_samples, p=[0.38, 0.28, 0.23, 0.11])
    segments = rng.choice(CUSTOMER_SEGMENTS, size=n_samples, p=[0.52, 0.30, 0.18])
    order_statuses = rng.choice(ORDER_STATUSES, size=n_samples, p=[0.33, 0.14, 0.18, 0.20, 0.10, 0.05])
    cat_idx = rng.integers(0, len(CATEGORIES), size=n_samples)
    category_ids = np.array([CATEGORIES[i][0] for i in cat_idx])
    category_names = [CATEGORIES[i][1] for i in cat_idx]
    department_ids = np.array([CATEGORIES[i][2] for i in cat_idx])
    department_names = [CATEGORIES[i][3] for i in cat_idx]
    quantities = rng.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.48, 0.22, 0.15, 0.09, 0.06])
    product_prices = np.round(rng.uniform(25.0, 420.0, size=n_samples), 2)
    discount_rates = np.round(rng.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.25], size=n_samples), 2)
    sales = np.round(product_prices * quantities, 2)
    item_discounts = np.round(sales * discount_rates, 2)
    item_total = np.round(sales - item_discounts, 2)
    profit_ratios = np.round(rng.normal(0.16, 0.18, size=n_samples).clip(-0.45, 0.50), 2)
    benefit_per_order = np.round(item_total * profit_ratios, 2)
    sales_per_customer = np.round(item_total * rng.uniform(1.0, 4.5, size=n_samples), 2)
    region_congestion = {
        "South America": 0.45, "Central America": 0.50, "Caribbean": 0.40,
        "Western Europe": 0.15, "Northern Europe": 0.10, "Southern Europe": 0.30,
        "Eastern Europe": 0.25, "Southeast Asia": 0.35, "Eastern Asia": 0.20,
        "South Asia": 0.55, "Oceania": 0.18, "West of USA": 0.12,
        "East of USA": 0.22, "US Center": 0.15, "Canada": 0.10,
        "North Africa": 0.60, "West Africa": 0.70, "East Africa": 0.65, "Southern Africa": 0.45,
    }
    mode_logit = {"First Class": 1.35, "Second Class": 0.85, "Same Day": 0.25, "Standard Class": -0.65}
    logits = (
        -0.75
        + np.array([mode_logit[m] for m in shipping_modes])
        + np.array([region_congestion[r] for r in order_regions]) * 1.45
        + (quantities - 1) * 0.28
        + discount_rates * 1.1
        + np.where(np.isin(order_statuses, ["ON_HOLD", "PENDING_PAYMENT"]), 0.55, 0.0)
        + np.where(segments == "Corporate", 0.15, 0.0)
        + rng.normal(0.0, 0.35, size=n_samples)
    )
    late_delivery_risk = (rng.uniform(0.0, 1.0, size=n_samples) < (1.0 / (1.0 + np.exp(-logits)))).astype(int)
    real_days = np.where(
        late_delivery_risk == 1,
        scheduled_days + rng.integers(1, 4, size=n_samples),
        np.maximum(0, scheduled_days - rng.integers(0, 2, size=n_samples)),
    )
    delivery_status = np.where(
        late_delivery_risk == 1,
        "Late delivery",
        np.where(real_days < scheduled_days, "Advance shipping", "Shipping on time"),
    )
    customer_ids = rng.integers(1000, 9999, size=n_samples)
    df = pd.DataFrame({
        "Type": payment_types, "Days for shipping (real)": real_days, "Days for shipment (scheduled)": scheduled_days,
        "Benefit per order": benefit_per_order, "Sales per customer": sales_per_customer,
        "Delivery Status": delivery_status, "Late_delivery_risk": late_delivery_risk,
        "Category Id": category_ids, "Category Name": category_names,
        "Customer City": order_cities, "Customer Country": order_countries,
        "Customer Fname": [f"CustFirst{i % 200}" for i in range(n_samples)], "Customer Id": customer_ids,
        "Customer Lname": [f"CustLast{i % 200}" for i in range(n_samples)], "Customer Segment": segments,
        "Customer State": order_states, "Customer Street": [f"{100 + (i % 900)} Logistics Way" for i in range(n_samples)],
        "Customer Zipcode": rng.integers(10000, 99999, size=n_samples).astype(str),
        "Department Id": department_ids, "Department Name": department_names,
        "Latitude": np.round(rng.uniform(-35.0, 55.0, size=n_samples), 6),
        "Longitude": np.round(rng.uniform(-120.0, 145.0, size=n_samples), 6),
        "Market": markets, "Order City": order_cities, "Order Country": order_countries,
        "Order Customer Id": customer_ids, "Order Item Discount": item_discounts,
        "Order Item Discount Rate": discount_rates, "Order Item Product Price": product_prices,
        "Order Item Profit Ratio": profit_ratios, "Order Item Quantity": quantities,
        "Sales": sales, "Order Item Total": item_total, "Order Profit Per Order": benefit_per_order,
        "Order Region": order_regions, "Order State": order_states, "Order Status": order_statuses,
        "Product Name": [f"{c} Pro Model {(i % 15) + 1}" for i, c in enumerate(category_names)],
        "Product Price": product_prices, "Shipping Mode": shipping_modes,
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df
