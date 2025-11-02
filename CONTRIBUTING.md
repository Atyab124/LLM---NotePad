# Contributing to Hallucination Delay Framework

Thank you for your interest in contributing to the Hallucination Delay Framework! This document provides guidelines and instructions for contributing.

## Table of Contents

1. [Code of Conduct](#code-of-conduct)
2. [How to Contribute](#how-to-contribute)
3. [Development Setup](#development-setup)
4. [Coding Standards](#coding-standards)
5. [Testing](#testing)
6. [Pull Request Process](#pull-request-process)
7. [Issue Reporting](#issue-reporting)

## Code of Conduct

### Our Pledge

We are committed to providing a welcoming and inclusive environment for all contributors, regardless of background or identity.

### Expected Behavior

- Be respectful and considerate
- Welcome newcomers and help them get started
- Focus on constructive feedback
- Accept responsibility and learn from mistakes

## How to Contribute

### Types of Contributions

We welcome:

- **Bug fixes**
- **New features**
- **Documentation improvements**
- **Test coverage expansion**
- **Performance optimizations**
- **New provider adapters**
- **Detection method improvements**

## Development Setup

### 1. Fork and Clone

```bash
# Fork the repository on GitHub
# Then clone your fork
git clone https://github.com/YOUR_USERNAME/hallucination-delay.git
cd hallucination-delay
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Development Dependencies

```bash
pip install -e ".[dev]"
```

### 4. Create a Branch

```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/your-bug-fix
```

## Coding Standards

### Python Style

We follow **PEP 8** with some modifications:

- **Line length:** 100 characters (not 79)
- **Formatter:** Black
- **Linter:** Ruff
- **Type hints:** Encouraged but not required

### Code Formatting

Format your code before committing:

```bash
# Format with Black
black src/ tests/

# Lint with Ruff
ruff check src/ tests/
```

### Type Hints

Use type hints for function signatures:

```python
from typing import List, Dict, Optional

def process_data(items: List[str], config: Dict[str, Any]) -> Optional[str]:
    """Process data with type hints."""
    pass
```

### Documentation

#### Docstrings

Use Google-style docstrings:

```python
def example_function(param1: str, param2: int) -> bool:
    """
    Short description of the function.

    Longer description with more details about what the function does
    and any important notes.

    Args:
        param1: Description of param1
        param2: Description of param2

    Returns:
        Description of return value

    Raises:
        ValueError: When param2 is negative
    """
    pass
```

#### Comments

- Write clear, concise comments
- Explain **why**, not **what**
- Update comments when changing code

## Testing

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_detector.py

# Run specific test
pytest tests/test_detector.py::test_detector_initialization
```

### Writing Tests

#### Unit Tests

Test individual components in isolation:

```python
def test_component_behavior():
    """Test specific component behavior."""
    component = Component(config)
    result = component.method(input)
    assert result == expected
```

#### Integration Tests

Test multiple components working together:

```python
def test_orchestrator_integration():
    """Test orchestrator coordinates components."""
    orchestrator = HallucinationOrchestrator(config)
    response, detection = orchestrator.process_user_message("test")
    assert response is not None
```

#### Test Coverage

Aim for:
- **Minimum:** 70% coverage
- **Target:** 85% coverage
- **100%** for critical detection logic

### Test Organization

```
tests/
├── test_adapters.py       # Adapter tests
├── test_components.py     # Component tests
├── test_detector.py       # Detector-specific tests
├── test_flash.py          # Flash summarizer tests
├── test_integration.py    # Integration tests
└── conftest.py            # Pytest fixtures
```

## Pull Request Process

### 1. Before Submitting

- [ ] Code follows style guidelines
- [ ] All tests pass
- [ ] New tests added for new features
- [ ] Documentation updated
- [ ] Commit messages are clear
- [ ] Branch is up to date with main

### 2. Commit Messages

Use clear, descriptive commit messages:

```bash
# Good
git commit -m "Add entropy-based hallucination detection"
git commit -m "Fix notepad trimming edge case when limit is 0"
git commit -m "Update README with deployment instructions"

# Bad
git commit -m "fix bug"
git commit -m "updates"
git commit -m "WIP"
```

### 3. Submit Pull Request

1. Push your branch to your fork
2. Open a Pull Request on GitHub
3. Fill out the PR template
4. Link related issues

### 4. PR Template

```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Documentation update
- [ ] Performance improvement

## Testing
- [ ] Unit tests added/updated
- [ ] Integration tests added/updated
- [ ] Manual testing completed

## Checklist
- [ ] Code follows style guidelines
- [ ] Self-review completed
- [ ] Documentation updated
- [ ] No new warnings
```

### 5. Review Process

- Maintainers will review your PR
- Address feedback and comments
- Make requested changes
- Once approved, PR will be merged

## Issue Reporting

### Bug Reports

Use the bug report template:

```markdown
**Describe the bug**
A clear description of what the bug is.

**To Reproduce**
Steps to reproduce:
1. Configure with '...'
2. Run '...'
3. See error

**Expected behavior**
What you expected to happen.

**Actual behavior**
What actually happened.

**Environment**
- OS: [e.g., Ubuntu 22.04]
- Python version: [e.g., 3.11]
- Framework version: [e.g., 0.1.0]
- Provider: [e.g., Ollama, OpenAI]

**Logs**
```
Paste relevant logs here
```

**Additional context**
Any other relevant information.
```

### Feature Requests

```markdown
**Feature description**
Clear description of the feature.

**Use case**
Why is this feature needed?

**Proposed solution**
How should it work?

**Alternatives considered**
Other approaches you've thought about.
```

## Development Guidelines

### Adding a New Provider

1. Create adapter class in `src/adapters/llm_adapter.py`
2. Implement required methods
3. Add to factory function
4. Update configuration schema
5. Add tests
6. Document in README

Example:

```python
class NewProviderAdapter(LLMProviderAdapter):
    """Adapter for NewProvider API"""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        # Initialize provider client
        
    def generate(self, prompt: str, stream: bool = False, **kwargs):
        # Implement generation
        pass
        
    def health_check(self) -> bool:
        # Implement health check
        pass
```

### Adding a Detection Method

1. Add method to `HallucinationDetector`
2. Integrate into `check()` pipeline
3. Add configuration options
4. Add tests
5. Document method and thresholds

### Extending the UI

1. Add components to `src/ui/streamlit_app.py`
2. Maintain consistent styling
3. Update session state management
4. Test responsiveness
5. Document new features

## Release Process

Maintainers will:

1. Update version in `pyproject.toml`
2. Update CHANGELOG.md
3. Create release tag
4. Build and publish to PyPI
5. Update documentation

## Getting Help

- **Questions:** Open a GitHub Discussion
- **Bugs:** Open a GitHub Issue
- **Chat:** Join our Discord (link in README)
- **Email:** maintainers@hallucination-delay.dev

## Recognition

Contributors will be:

- Listed in CONTRIBUTORS.md
- Mentioned in release notes
- Credited in documentation

Thank you for contributing to the Hallucination Delay Framework! 🎉

