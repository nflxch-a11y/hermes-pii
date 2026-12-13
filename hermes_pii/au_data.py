"""Static word lists for the Australian recognizers and PERSON false-positive filters.

Kept in one module on purpose. Entries are generic Australian retail/utility brands and
document vocabulary; nothing here is derived from any evaluation data.
"""

STATES_ABBR = ("NSW", "VIC", "QLD", "WA", "SA", "TAS", "ACT", "NT")
STATES_FULL = (
    "New South Wales", "Victoria", "Queensland", "Western Australia", "South Australia",
    "Tasmania", "Australian Capital Territory", "Northern Territory",
)

# Street types: full names and common Australia Post abbreviations. Generic English words that
# are rarely street types in practice (Green, Hill, Point, Run, View, ...) are left out on purpose
# because product lines such as "2 PACK FRESH GREEN" would otherwise look like addresses.
STREET_TYPES = (
    "Street", "St", "Road", "Rd", "Avenue", "Ave", "Av", "Crescent", "Cres", "Court", "Ct", "Crt",
    "Place", "Pl", "Drive", "Dr", "Drv", "Parade", "Pde", "Terrace", "Tce", "Highway", "Hwy",
    "Boulevard", "Boulevarde", "Blvd", "Bvd", "Way", "Lane", "Ln", "Close", "Cl", "Esplanade", "Esp",
    "Circuit", "Cct", "Grove", "Gr", "Gve", "Square", "Sq", "Parkway", "Pkwy", "Freeway", "Fwy",
    "Promenade", "Mews", "Rise", "Gardens", "Gdns", "Ridge", "Rdge", "Heights", "Hts", "Retreat",
    "Rtt", "Glade", "Cove", "Vista", "Loop", "Walk", "Wlk", "Trail", "Row", "Circle", "Cir", "Quay",
    "Wharf", "Arcade", "Concourse", "Corso", "Vale", "Glen",
)

# Unit-level designators that may precede a street number.
UNIT_PREFIXES = (
    "Unit", "Apartment", "Apt", "Flat", "Suite", "Ste", "Shop", "Level", "Lvl", "Lot",
    "Floor", "Villa", "Townhouse", "Building", "Bldg", "Office", "Factory", "Room",
)

# Labels that mark a number as an invoice/receipt/order/reference/product code (R5).
NEGATIVE_LABELS = (
    "invoice", "inv", "tax invoice", "receipt", "rcpt", "order", "ord", "reference", "ref", "ref no",
    "customer reference", "customer ref", "crn", "payment reference", "biller code", "bpay",
    "transaction", "txn", "trans", "auth", "authorisation", "authorization", "approval", "terminal",
    "tid", "mid", "merchant id", "stan", "rrn", "batch", "barcode", "ean", "apn", "sku", "plu", "upc",
    "item", "part", "product", "model", "serial", "s/n", "tracking", "consignment", "booking", "ticket",
    "docket", "quote", "job", "case", "claim", "policy", "nmi", "mirn", "meter", "page", "qty", "quantity",
)

# PERSON false-positive filters --------------------------------------------------------------

# Multi-word brand phrases: a PERSON span inside one of these is dropped.
DENY_PHRASES = (
    "Bunnings Warehouse", "JB Hi-Fi", "JB HiFi", "Origin Energy", "Urban Utilities", "Chemist Warehouse",
    "Dan Murphy's", "Dan Murphys", "Dan Murphy", "Big W", "Harvey Norman", "The Good Guys", "Mitre 10",
    "Total Tools", "Supercheap Auto", "Hungry Jack's", "Hungry Jacks", "Guzman y Gomez", "Red Energy",
    "Energy Australia", "Sydney Water", "Yarra Valley Water", "South East Water", "Uber Eats",
    "Virgin Australia", "Australia Post", "Commonwealth Bank", "Bendigo Bank", "Aussie Broadband",
    "Coles Express", "Reddy Express", "Woolworths Metro", "Tim Tam", "Tim Tams", "Arnott's",
    "Domino's", "McDonald's", "Officeworks", "Priceline Pharmacy", "Terry White", "Amcal",
)

# Single tokens that, when they make up the whole span, are not a person's name.
DENY_TOKENS = frozenset(t.lower() for t in (
    # brands (deliberately excluding tokens that are common given names or surnames)
    "Woolworths", "Woolies", "Coles", "Aldi", "IGA", "Bunnings", "Kmart", "Target", "Officeworks",
    "Telstra", "Optus", "Vodafone", "TPG", "Origin", "AGL", "EnergyAustralia", "Alinta", "Medibank",
    "Bupa", "NIB", "HCF", "Priceline", "BWS", "Liquorland", "Myer", "Uber", "Menulog", "DoorDash",
    "Qantas", "Jetstar", "CommBank", "Westpac", "ANZ", "NAB", "ING", "Macquarie", "Ampol", "Caltex",
    "Shell", "BP", "Spotlight", "Rebel", "Repco", "Amazon", "eBay", "Apple", "Google", "Microsoft",
    "Netflix", "Spotify", "Linkt", "Transurban", "Myki", "Ikea", "Foxtel", "Kogan", "Petbarn",
    "Hi-Fi", "HiFi", "JB", "Metro", "Express", "Warehouse", "Utilities", "Energy", "Water", "Gas",
    "Supermarket", "Supermarkets", "Pharmacy", "Chemist", "Store", "Stores", "Pty", "Ltd", "Limited",
    "Group", "Australia", "Australian", "Holdings", "Services", "Retail", "Online", "Mobile",
    "KFC", "Domino's", "McDonald's", "Arnott's", "Cadbury", "Nestle", "Kellogg's", "Sanitarium",
    # document and receipt vocabulary
    "Tax", "Invoice", "Receipt", "Subtotal", "Total", "GST", "Qty", "EFTPOS", "Visa", "Mastercard",
    "Amex", "Due", "Date", "Amount", "Balance", "Customer", "Account", "Statement", "Billing", "Period",
    "Ref", "Reference", "Order", "Item", "Description", "SKU", "Price", "Discount", "Rounding",
    "Change", "Cash", "Card", "Paid", "Payment", "BPAY", "Biller", "Code", "Thank", "Thanks", "ABN",
    "ACN", "Phone", "Email", "Time", "Bill", "Summary", "Usage", "Supply", "Charge", "Charges",
    "Credit", "Debit", "Refund", "Delivery", "Pickup", "Member", "Rewards", "Points", "Everyday",
    "Flybuys", "Saving", "Savings", "Special", "Promo", "Voucher", "Gift", "Tap", "Contactless",
    "Approved", "Declined", "Purchase", "Original", "Full", "Cream", "Milk",
))

# Words that mark the following capitalised words as a person even in ALL CAPS or on a price line.
PERSON_CUES = (
    "mr", "mrs", "ms", "miss", "mx", "dr", "prof", "sir", "dame", "name", "attn", "attention",
    "customer name", "account name", "account holder", "cardholder", "served by", "cashier", "dear",
    "to", "from", "patient", "member", "contact", "signed", "bill to", "ship to", "deliver to",
)

# Trade and business-type words: a person-like token followed by one of these (on the same line,
# single-spaced) is a business name such as "X & Y Butchers", "Given's Kitchen", "O'Surname Tyres".
BUSINESS_WORDS = (
    "Butcher", "Butchers", "Butchery", "Bakery", "Bakeries", "Bakehouse", "Bakers", "Patisserie", "Kitchen",
    "Kitchens", "Cafe", "Café", "Coffee House", "Espresso", "Restaurant", "Bistro", "Eatery", "Diner", "Grill",
    "Pizzeria", "Pizza", "Sushi", "Noodle House", "Tavern", "Hotel", "Pub", "Bar", "Brewery", "Brewing",
    "Winery", "Wines", "Cellars", "Distillery", "Deli", "Delicatessen", "Grocer", "Grocers", "Greengrocer",
    "Fruit Market", "Markets", "Seafood", "Seafoods", "Meats", "Smallgoods", "Dairy", "Orchard", "Orchards",
    "Farm", "Farms", "Nursery", "Florist", "Florists", "Flowers", "Tyres", "Tyre", "Motors", "Motor Works",
    "Auto", "Autos", "Automotive", "Mechanical", "Mechanics", "Panel Beaters", "Smash Repairs", "Garage",
    "Plumbing", "Plumbers", "Electrical", "Electrics", "Electricians", "Roofing", "Painting", "Painters",
    "Carpentry", "Joinery", "Cabinets", "Builders", "Building", "Constructions", "Construction",
    "Landscaping", "Landscapes", "Gardens", "Fencing", "Concreting", "Tiling", "Glass", "Glazing", "Removals",
    "Transport", "Logistics", "Couriers", "Cleaning", "Laundry", "Dry Cleaners", "Barber", "Barbers",
    "Salon", "Hair", "Beauty", "Fitness", "Gym", "Pilates", "Yoga", "Dental", "Dentistry", "Medical",
    "Clinic", "Physio", "Physiotherapy", "Chiropractic", "Optometrists", "Optical", "Vet", "Veterinary",
    "Pharmacy", "Chemist", "Chemists", "Hardware", "Timber", "Supplies", "Trading", "Traders", "Imports",
    "Enterprises", "Industries", "Accounting", "Accountants", "Bookkeeping", "Legal", "Lawyers",
    "Solicitors", "Conveyancing", "Realty", "Real Estate", "Properties", "Consulting", "Studio", "Studios",
    "Design", "Print", "Printing", "Newsagency", "Books", "Bookshop", "Toys", "Jewellers", "Jewellery",
    "Pty", "Ltd", "Limited", "& Co", "& Sons", "Sons", "Bros", "Brothers", "Store", "Stores", "Shop",
    "Emporium", "Supermarket", "Foods", "Catering", "Cakes", "Pies", "Pantry", "Provisions",
)

# Product nouns: a capitalised token directly before one of these is a variety ("<Name> apples").
PRODUCT_NOUNS = (
    "apple", "apples", "pear", "pears", "plum", "plums", "peach", "peaches", "grapes", "mango", "mangoes",
    "orange", "oranges", "potato", "potatoes", "tomato", "tomatoes", "onion", "onions", "lettuce",
    "cabbage", "pumpkin", "olive", "olives", "tea", "coffee", "beans", "beef", "lamb", "pork", "chicken",
    "steak", "mince", "sausages", "ham", "bacon", "salad", "salads", "sauce", "cheese", "bread", "loaf",
    "rolls", "pie", "tart", "cake", "biscuits", "cookies", "chocolate", "honey", "jam", "yoghurt",
    "wine", "shiraz", "chardonnay", "riesling", "pinot", "cider", "ale", "lager", "beer", "gin", "rum",
    "roses", "rose bush", "seeds", "seedlings", "soap", "shampoo", "paint", "rice", "pasta", "oil",
)

# Document and job-title vocabulary that spaCy tags as PERSON when capitalised.
EXTRA_DENY_TOKENS = frozenset(t.lower() for t in (
    "Payslip", "Remittance", "Medicare", "Licence", "License", "Lic", "Contractor", "Marketing", "Lead",
    "Director", "Officer", "Coordinator", "Consultant", "Specialist", "Assistant", "Engineer", "Designer",
    "Developer", "Administrator", "Supervisor", "Manager", "Owner", "Proprietor", "Prop", "Regards",
    "Kind", "Best", "Cheers", "Hi", "Hello", "Dear", "Notice", "Rates", "Council", "Station", "Register",
))
DENY_TOKENS = DENY_TOKENS | EXTRA_DENY_TOKENS
