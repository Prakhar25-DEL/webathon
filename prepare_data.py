import pandas as pd

print("Loading bid file...")
bid_df = pd.read_csv("bid.06.txt", sep="\t", header=None, low_memory=False)

print("Loading click file...")
clk_df = pd.read_csv("clk.06.txt", sep="\t", header=None, low_memory=False)

print("Loading conversion file...")
conv_df = pd.read_csv("conv.06.txt", sep="\t", header=None, low_memory=False)

print("Bid shape:", bid_df.shape)
print("Click shape:", clk_df.shape)
print("Conversion shape:", conv_df.shape)

# ✅ Rename ONLY bid file (21 columns)
bid_columns = [
    "bidid", "timestamp", "ipinyouid", "useragent",
    "IP", "region", "city", "adexchange",
    "domain", "adslotid", "adslotwidth",
    "adslotheight", "adslotvisibility",
    "adslotformat", "adslotfloorprice",
    "creativeid", "bidprice", "payprice",
    "keypage", "advertiser", "usertag"
]

bid_df.columns = bid_columns

# ✅ Extract only bidid from click & conversion (column 0)
clk_df = clk_df[[0]].copy()
clk_df.columns = ["bidid"]
clk_df["click"] = 1

conv_df = conv_df[[0]].copy()
conv_df.columns = ["bidid"]
conv_df["conversion"] = 1

print("Merging click data...")
final_df = bid_df.merge(clk_df, on="bidid", how="left")

print("Merging conversion data...")
final_df = final_df.merge(conv_df, on="bidid", how="left")

print("Filling missing values...")
final_df["click"] = final_df["click"].fillna(0).astype(int)
final_df["conversion"] = final_df["conversion"].fillna(0).astype(int)

print("Saving final dataset...")
final_df.to_csv("final_dataset.csv", index=False)

print("DONE ✅")
print(final_df[["click", "conversion"]].value_counts())
