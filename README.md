# NLP Text Analytics & Sentiment Engine

Ever wondered what makes articles tick? This tool grabs articles from URLs and tells you everything about them - how positive or negative they are, how hard they are to read, what topics they cover, and a whole lot more. Think of it as your personal article analyzer that does all the heavy lifting for you.

## What Does This Thing Do?

In plain English, here's what you get:

**🕷️ Grabs Articles from the Web**
Just give it a list of URLs and it'll fetch all the articles for you. No copy-pasting needed.

**😊😢 Figures Out the Mood**
Is the article happy, sad, angry, or just meh? It counts positive and negative words and gives you a score.

**📖 Checks Reading Difficulty**
Ever read something and thought "wow, that's complicated"? This tells you exactly how hard an article is to read - like if it's 6th grade level or college level.

**🤖 Groups Similar Articles**
Using some machine learning magic, it finds articles that are similar to each other and groups them together.

**🎯 Discovers Topics**
What are people writing about? It automatically finds the main topics across all your articles.

**📊 Makes Pretty Charts**
Because who doesn't love a good visualization? You get charts, graphs, word clouds - the whole package.

**� Exportis Everything to Excel**
All the data gets neatly organized in an Excel file that you can open and analyze further.

## Getting Started

### What You Need

- Python 3.8 or newer (if you don't have it, grab it from python.org)
- That's pretty much it!

### Installation (Don't Worry, It's Easy)

**Step 1: Get the code**

Download this project or clone it:
```bash
git clone https://github.com/kkhatke/NLP-Text-Analytics-Sentiment-Engine.git
cd NLP-Text-Analytics-Sentiment-Engine
```

**Step 2: Set up a virtual environment** (optional but recommended)

Think of this as a clean room for your Python packages:
```bash
# Windows folks:
python -m venv venv
venv\Scripts\activate

# Mac/Linux folks:
python3 -m venv venv
source venv/bin/activate
```

**Step 3: Install the packages**

This grabs all the tools we need:
```bash
pip install -r requirements.txt
```

**Step 4: Download some language data**

We need some dictionaries for the text analysis:
```bash
python setup_nltk.py
```

That's it! You're ready to roll.

### What Gets Installed?

Here are the main tools we use (don't worry about memorizing these):
- **pandas** - Handles Excel files and data
- **requests & beautifulsoup4** - Grabs stuff from websites
- **nltk** - Does the language processing magic
- **scikit-learn** - Machine learning stuff
- **matplotlib & seaborn** - Makes the pretty charts
- **wordcloud** - Creates those cool word clouds

## How to Use It

### The Simplest Way

1. Create an Excel file called `Input.xlsx` with two columns: `URL_ID` and `URL`
2. Run this command:
```bash
python main.py
```
3. Grab a coffee ☕ (it might take a few minutes depending on how many articles you have)
4. Check your results:
   - `Output_completed.xlsx` - All your data in one neat Excel file
   - `reports/` folder - Pretty charts and visualizations
   - `files/` folder - The actual article text we grabbed

### Want to Use Your Own Files?

No problem! Just tell it which files to use:
```bash
python main.py --input my_articles.xlsx --output my_results.xlsx
```

### Playing with Settings

You can tweak how the analysis works:

```bash
# Want more article groups? Change the number of clusters
python main.py --n-clusters 10

# Want to find more topics?
python main.py --n-topics 8

# Combine whatever you want
python main.py --input data.xlsx --n-clusters 7 --n-topics 5
```

### All the Options (If You're Curious)

| What to Type | What It Does | Default |
|--------------|--------------|---------|
| `--input` or `-i` | Your Excel file with URLs | `Input.xlsx` |
| `--output` or `-o` | Where to save results | `Output_completed.xlsx` |
| `--n-clusters` | How many groups to make | `5` |
| `--n-topics` | How many topics to find | `5` |
| `--log-level` | How chatty you want it (DEBUG/INFO/WARNING/ERROR) | `INFO` |
| `--articles-dir` | Where to save article text | `files` |
| `--reports-dir` | Where to save charts | `reports` |

## Advanced: Using a Config File

If you're running this a lot with the same settings, you can save them in a `config.json` file:

```json
{
  "input_excel": "Input.xlsx",
  "output_excel": "Output_completed.xlsx",
  "n_clusters": 5,
  "n_topics": 5,
  "log_level": "INFO"
}
```

Then just run:
```bash
python main.py --config config.json
```

Here's what you can configure:
- **input_excel** - Which Excel file to read
- **output_excel** - Where to save results
- **n_clusters** - How many groups to make (default: 5)
- **n_topics** - How many topics to find (default: 5)
- **articles_dir** - Where to save article text (default: "files")
- **reports_dir** - Where to save charts (default: "reports")
- **log_level** - How much info to show (INFO is good for most people)

## Setting Up Your Input File

Your Excel file needs just two columns - that's it!

| URL_ID | URL |
|--------|-----|
| 1 | https://example.com/article1 |
| 2 | https://example.com/article2 |
| 3 | https://example.com/article3 |

**Important stuff:**
- Save it as `.xlsx` (regular Excel format)
- Column names must be exactly `URL_ID` and `URL` (case matters!)
- URL_ID should be a number (1, 2, 3, etc.)
- URLs should be the full address (starting with http:// or https://)

## What You Get Back

### The Excel File

You'll get an Excel file with tons of columns. Here's what they mean:

**Basic Info:**
- URL_ID and URL (same as your input)

**Sentiment Stuff (Is it happy or sad?):**
- POSITIVE SCORE - How many positive words
- NEGATIVE SCORE - How many negative words  
- POLARITY SCORE - Overall mood (-1 = super negative, +1 = super positive)
- SUBJECTIVITY SCORE - Is it opinion or facts? (0 = all facts, 1 = all opinion)

**Readability Stuff (How hard is it to read?):**
- AVG SENTENCE LENGTH - Average words per sentence
- FOG INDEX - Reading difficulty (higher = harder to read)
- COMPLEX WORD COUNT - Number of big/complicated words
- WORD COUNT - Total words
- PERSONAL PRONOUNS - How many times they say "I", "we", etc.

**Machine Learning Stuff:**
- CLUSTER_LABEL - Which group this article belongs to
- SENTIMENT_CLASS - Simple label: Positive, Negative, or Neutral
- TOP_KEYWORDS - The most important words in the article

### The Charts and Visualizations

In the `reports/` folder you'll find:

1. **sentiment_distribution.png** - Pie chart showing positive vs negative articles
2. **metric_histograms.png** - Charts showing the spread of different metrics
3. **correlation_matrix.png** - Which metrics are related to each other
4. **cluster_visualization.png** - A cool 2D map of how articles group together
5. **word_cloud.png** - Big word cloud of the most common words
6. **summary_report.html** - Open this in your browser for a nice summary of everything

## Understanding the Numbers

Let me break down what these metrics actually mean in plain English:

### Sentiment Scores

**POSITIVE SCORE** - Counts words like "great", "excellent", "wonderful"
- Higher number = more positive vibes

**NEGATIVE SCORE** - Counts words like "terrible", "awful", "bad"  
- Higher number = more negative vibes

**POLARITY SCORE** - The overall mood
- Close to +1 = Very positive
- Close to 0 = Neutral/balanced
- Close to -1 = Very negative

**SUBJECTIVITY SCORE** - Opinion vs facts
- Close to 0 = Mostly facts and data
- Close to 1 = Mostly opinions and feelings

### Readability Scores

**FOG INDEX** - How hard is it to read?
- 6 = Easy (6th grade level)
- 9-12 = Normal (high school level)
- 13-16 = Tough (college level)
- 17+ = Very tough (graduate level)

**AVG SENTENCE LENGTH** - Average words per sentence
- Shorter = easier to read
- Longer = more complex

**COMPLEX WORD COUNT** - Words with lots of syllables
- More complex words = harder to read

**PERSONAL PRONOUNS** - How many times they say "I", "we", "my", etc.
- High count = more personal/conversational
- Low count = more formal/objective

### Machine Learning Stuff

**CLUSTER_LABEL** - Which group does this article belong to?
- Articles with the same number are similar to each other
- Like organizing books by genre

**SENTIMENT_CLASS** - Simple label
- Positive, Negative, or Neutral
- Easier to understand than the polarity score

**TOP_KEYWORDS** - The most important words
- Tells you what the article is really about
- Great for quick scanning

## How It's Organized

Here's what's in the project (you don't need to touch most of this):

```
nlp-text-analytics-sentiment-engine/
│
├── src/                    # All the code that does the work
│   ├── scraper/           # Grabs articles from websites
│   ├── cleaner/           # Cleans up the text
│   ├── analyzers/         # Calculates sentiment and readability
│   ├── ml/                # Does the machine learning magic
│   ├── analytics/         # Makes the charts and reports
│   └── pipeline/          # Ties everything together
│
├── data/                  # Data files directory
│   ├── dictionaries/      # Lists of positive and negative words
│   └── stopwords/         # Lists of common words to ignore
│
├── files/                 # Where article text gets saved
├── reports/               # Where your charts end up
│
├── main.py               # The main script you run
├── requirements.txt      # List of packages to install
└── README.md            # You're reading it!
```

**What each part does:**
- **scraper** - Downloads articles from the web
- **cleaner** - Removes junk and common words
- **analyzers** - Figures out sentiment and readability
- **ml** - Groups articles and finds topics
- **analytics** - Creates all the visualizations
- **pipeline** - The conductor that makes everything work together

## Real Examples

### Just Getting Started?

```bash
python main.py
```
That's it! It'll look for `Input.xlsx` and create `Output_completed.xlsx` plus all the charts.

### Analyzing Tech Articles?

```bash
python main.py --input tech_articles.xlsx --output tech_results.xlsx
```

### Want More Groups?

```bash
python main.py --n-clusters 10 --n-topics 8
```
This will create 10 article groups and find 8 main topics.

### Something Not Working?

```bash
python main.py --log-level DEBUG
```
This shows you way more details about what's happening - useful for troubleshooting.

## When Things Go Wrong

**"Can't find nltk" or similar errors**
```bash
pip install -r requirements.txt
```
You probably forgot to install the packages.

**"Resource punkt not found"**
```bash
python setup_nltk.py
```
You need to download the language data.

**"Can't find Input.xlsx"**
Make sure your Excel file is in the same folder as main.py, or tell it where to look:
```bash
python main.py --input path/to/your/file.xlsx
```

**Articles aren't downloading**
- Check your internet connection
- Make sure the URLs are valid
- Some websites block scrapers - not much we can do about that
- Try running with `--log-level DEBUG` to see what's happening

## Want to Help Make This Better?

Found a bug? Have an idea? Check out [CONTRIBUTING.md](CONTRIBUTING.md) for how to contribute. We're friendly, promise!

## Questions?

1. Check the troubleshooting section above
2. Look through existing GitHub issues
3. Can't find an answer? Open a new issue and we'll help you out

## Credits

Big thanks to:
- NLTK for the language processing tools
- scikit-learn for the machine learning stuff
- All the awesome open-source libraries that make this possible

## License

MIT License - basically, use it however you want!

---

**Built for anyone who needs to analyze a bunch of articles and doesn't want to do it manually** 🚀
