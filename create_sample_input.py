"""
Script to create a sample Input.xlsx file for testing the text analysis system.
This file contains 10 sample URLs from various news sources.
"""

import pandas as pd

# Sample URLs for testing - mix of different news sources and topics
sample_data = {
    "URL_ID": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "URL": [
        "https://www.bbc.com/news/technology",
        "https://www.theguardian.com/world/climate-change",
        "https://www.reuters.com/business/finance",
        "https://www.nytimes.com/section/health",
        "https://www.cnn.com/business/tech",
        "https://www.forbes.com/innovation",
        "https://www.bloomberg.com/markets",
        "https://www.wsj.com/news/technology",
        "https://www.economist.com/science-and-technology",
        "https://www.nature.com/news",
    ],
}

# Create DataFrame
df = pd.DataFrame(sample_data)

# Save to Excel file
output_file = "Input_sample.xlsx"
df.to_excel(output_file, index=False, sheet_name="Sheet1")

print(f"Sample input file created: {output_file}")
print(f"\nFile contains {len(df)} sample URLs")
print("\nExpected format:")
print("  - Column 1: URL_ID (integer) - Unique identifier for each article")
print("  - Column 2: URL (string) - Web URL to scrape article content from")
print("\nNote: These are placeholder URLs. Replace with actual article URLs for real analysis.")
print("\nTo use this file:")
print("  1. Copy Input_sample.xlsx to Input.xlsx")
print("  2. Replace the URLs with actual article URLs you want to analyze")
print("  3. Run the text analysis system: python main.py")
