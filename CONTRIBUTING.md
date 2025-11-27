# Contributing to Text Analysis System

Thank you for your interest in contributing to the Text Analysis System! We welcome contributions from the community and are grateful for your support.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [How Can I Contribute?](#how-can-i-contribute)
- [Getting Started](#getting-started)
- [Development Workflow](#development-workflow)
- [Coding Standards](#coding-standards)
- [Testing Guidelines](#testing-guidelines)
- [Submitting Changes](#submitting-changes)
- [Reporting Bugs](#reporting-bugs)
- [Suggesting Enhancements](#suggesting-enhancements)

## Code of Conduct

This project adheres to a code of conduct that all contributors are expected to follow. Please be respectful and constructive in all interactions.

### Our Standards

- Use welcoming and inclusive language
- Be respectful of differing viewpoints and experiences
- Gracefully accept constructive criticism
- Focus on what is best for the community
- Show empathy towards other community members

## How Can I Contribute?

### Reporting Bugs

Before creating bug reports, please check existing issues to avoid duplicates. When creating a bug report, include as many details as possible:

- **Use a clear and descriptive title**
- **Describe the exact steps to reproduce the problem**
- **Provide specific examples** (input files, URLs, configuration)
- **Describe the behavior you observed** and what you expected
- **Include log files** (`text_analysis.log`)
- **Specify your environment** (OS, Python version, package versions)

### Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. When creating an enhancement suggestion:

- **Use a clear and descriptive title**
- **Provide a detailed description** of the suggested enhancement
- **Explain why this enhancement would be useful**
- **List any alternative solutions** you've considered
- **Include mockups or examples** if applicable

### Pull Requests

We actively welcome your pull requests:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Add or update tests as needed
5. Ensure all tests pass
6. Update documentation
7. Commit your changes (`git commit -m 'Add amazing feature'`)
8. Push to the branch (`git push origin feature/amazing-feature`)
9. Open a Pull Request

## Getting Started

### Development Setup

1. **Fork and clone the repository**

```bash
git clone https://github.com/yourusername/text-analysis-system.git
cd text-analysis-system
```

2. **Create a virtual environment**

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies including development tools**

```bash
pip install -r requirements.txt
```

4. **Download NLTK data**

```bash
python setup_nltk.py
```

5. **Run tests to verify setup**

```bash
pytest tests/
```

## Development Workflow

### Branch Naming Convention

- `feature/` - New features (e.g., `feature/add-pdf-export`)
- `bugfix/` - Bug fixes (e.g., `bugfix/fix-encoding-error`)
- `docs/` - Documentation updates (e.g., `docs/update-readme`)
- `refactor/` - Code refactoring (e.g., `refactor/improve-scraper`)
- `test/` - Test additions or modifications (e.g., `test/add-sentiment-tests`)

### Commit Message Guidelines

Write clear, concise commit messages:

```
<type>: <subject>

<body>

<footer>
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting, no logic change)
- `refactor`: Code refactoring
- `test`: Adding or updating tests
- `chore`: Maintenance tasks

**Example:**

```
feat: Add PDF export functionality for reports

- Implement PDF generation using ReportLab
- Add configuration option for PDF output
- Update documentation with PDF export examples

Closes #123
```

## Coding Standards

### Python Style Guide

We follow [PEP 8](https://www.python.org/dev/peps/pep-0008/) style guidelines:

- Use 4 spaces for indentation (no tabs)
- Maximum line length: 100 characters
- Use descriptive variable names
- Add docstrings to all modules, classes, and functions
- Use type hints for function parameters and return values

### Code Formatting

We use **Black** for code formatting:

```bash
# Format all Python files
black src/ tests/

# Check formatting without making changes
black --check src/ tests/
```

### Linting

We use **flake8** for linting:

```bash
# Run linter
flake8 src/ tests/

# Configuration in .flake8 or setup.cfg
```

### Type Checking

We use **mypy** for static type checking:

```bash
# Run type checker
mypy src/

# Configuration in mypy.ini or setup.cfg
```

### Documentation Style

Use Google-style docstrings:

```python
def calculate_sentiment(text: str, dictionary: Dict[str, List[str]]) -> Dict[str, float]:
    """
    Calculate sentiment scores for the given text.
    
    Args:
        text: The input text to analyze
        dictionary: Dictionary containing positive and negative word lists
        
    Returns:
        Dictionary with keys 'positive_score', 'negative_score', 
        'polarity_score', and 'subjectivity_score'
        
    Raises:
        ValueError: If text is empty or dictionary is invalid
        
    Example:
        >>> scores = calculate_sentiment("Great product!", word_dict)
        >>> print(scores['polarity_score'])
        0.8
    """
```

## Testing Guidelines

### Writing Tests

- Write tests for all new features
- Maintain or improve code coverage (target: >80%)
- Use descriptive test names: `test_<function>_<scenario>_<expected_result>`
- Use pytest fixtures for common setup
- Mock external dependencies (HTTP requests, file I/O)

### Test Structure

```python
def test_sentiment_analyzer_positive_text_returns_high_score():
    """Test that positive text returns a high positive score."""
    # Arrange
    analyzer = SentimentAnalyzer()
    text = "excellent wonderful amazing great"
    
    # Act
    result = analyzer.analyze(text)
    
    # Assert
    assert result['positive_score'] > 0
    assert result['polarity_score'] > 0.5
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage report
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_sentiment_analyzer.py

# Run specific test
pytest tests/test_sentiment_analyzer.py::test_positive_text

# Run with verbose output
pytest -v
```

### Test Coverage

Check coverage after running tests:

```bash
# Generate HTML coverage report
pytest --cov=src --cov-report=html

# Open htmlcov/index.html in browser
```

## Submitting Changes

### Pull Request Process

1. **Update documentation** - Ensure README.md and docstrings are updated
2. **Add tests** - Include tests for new functionality
3. **Run all tests** - Ensure all tests pass locally
4. **Format code** - Run Black and flake8
5. **Update CHANGELOG** - Add entry describing your changes
6. **Create PR** - Provide clear description of changes

### Pull Request Template

```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update

## Testing
- [ ] All existing tests pass
- [ ] New tests added for new functionality
- [ ] Manual testing completed

## Checklist
- [ ] Code follows style guidelines
- [ ] Self-review completed
- [ ] Documentation updated
- [ ] No new warnings generated
- [ ] Tests added and passing
```

### Review Process

- At least one maintainer review is required
- Address all review comments
- Keep PR scope focused and manageable
- Be responsive to feedback
- Squash commits before merging (if requested)

## Reporting Bugs

### Bug Report Template

```markdown
**Describe the bug**
A clear and concise description of what the bug is.

**To Reproduce**
Steps to reproduce the behavior:
1. Run command '...'
2. With input file '...'
3. See error

**Expected behavior**
What you expected to happen.

**Actual behavior**
What actually happened.

**Screenshots/Logs**
If applicable, add screenshots or log file contents.

**Environment:**
- OS: [e.g., Windows 10, macOS 12.0, Ubuntu 20.04]
- Python Version: [e.g., 3.9.7]
- Package Versions: [run `pip list`]

**Additional context**
Any other context about the problem.
```

## Suggesting Enhancements

### Enhancement Request Template

```markdown
**Is your feature request related to a problem?**
A clear description of the problem.

**Describe the solution you'd like**
A clear description of what you want to happen.

**Describe alternatives you've considered**
Alternative solutions or features you've considered.

**Additional context**
Any other context, mockups, or examples.

**Would you like to implement this feature?**
Let us know if you're interested in contributing the implementation.
```

## Development Tips

### Useful Commands

```bash
# Install in development mode
pip install -e .

# Run specific module
python -m src.scraper.article_scraper

# Profile code performance
python -m cProfile -o profile.stats main.py

# Generate documentation
pdoc --html --output-dir docs src/
```

### Debugging

- Use `--log-level DEBUG` for detailed logging
- Add breakpoints with `import pdb; pdb.set_trace()`
- Check `text_analysis.log` for error details
- Use pytest's `-s` flag to see print statements

### Common Development Tasks

**Adding a new analyzer:**
1. Create new file in `src/analyzers/`
2. Implement analyzer class with required methods
3. Add tests in `tests/test_<analyzer>.py`
4. Integrate into `DataPipeline`
5. Update documentation

**Adding a new metric:**
1. Add calculation method to appropriate analyzer
2. Update output column list in pipeline
3. Add metric description to README
4. Add tests for new metric

**Adding a new visualization:**
1. Add plot method to `AnalyticsGenerator`
2. Call method in `generate_visualizations()`
3. Update documentation with visualization description
4. Add example image to README

## Questions?

If you have questions about contributing:

1. Check existing documentation
2. Search closed issues for similar questions
3. Open a new issue with the `question` label
4. Reach out to maintainers

## Recognition

Contributors will be recognized in:
- README.md contributors section
- Release notes
- Project documentation

Thank you for contributing to Text Analysis System! 🎉
