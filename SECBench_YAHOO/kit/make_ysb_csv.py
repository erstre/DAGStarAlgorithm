"""YAHOO streaming benchmark events for the SECBench data generator (step 3). Usage: python3 make_ysb_csv.py data.csv [rows]
Columns: user_id,page_id,ad_id,ad_type,event_type,ip_address  (the generator appends the emission timestamp in microseconds)"""
import sys, random, uuid
random.seed(7); n = int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000
ads = [f'ad-{i:04d}' for i in range(1000)]
with open(sys.argv[1], 'w') as f:
    for _ in range(n):
        f.write(f"{uuid.UUID(int=random.getrandbits(128))},{uuid.UUID(int=random.getrandbits(128))},{random.choice(ads)},"
                f"{random.choice(['banner','modal','sponsored-search','mail','mobile'])},{random.choice(['view','click','purchase'])},1.2.3.4\n")
