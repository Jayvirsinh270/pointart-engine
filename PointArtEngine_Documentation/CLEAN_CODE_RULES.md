# CLEAN_CODE_RULES.md

# Professional Coding, Maintainability and Extensibility Rules

This document defines mandatory engineering standards for PointArt
Engine. Every developer and AI coding assistant must follow these rules
when creating, modifying, reviewing or debugging code.

The goal is not merely to make code run. The goal is to make the code
understandable, testable, reliable, maintainable and easy to extend.

------------------------------------------------------------------------

## 1. Core engineering principles

1.  Write code for the next developer who must understand and maintain
    it.
2.  Prefer clarity over cleverness.
3.  Keep each module, class and function focused on one responsibility.
4.  Build small, composable components rather than large, tightly
    coupled systems.
5.  Avoid unnecessary complexity and premature optimization.
6.  Make behavior explicit; avoid hidden side effects.
7.  Fix the underlying cause of a bug instead of hiding its symptoms.
8.  Do not sacrifice architecture or readability just to finish a task
    faster.
9.  Follow existing project conventions unless there is a documented
    reason to improve them.
10. Do not add abstractions that have no current use or clear near-term
    purpose.

## 2. File and module size

-   Never put an entire feature or application into one huge file.
-   Do not create files containing thousands of lines when the content
    can be separated into cohesive modules.
-   There is no universal maximum line count, but treat a file
    approaching 500 lines as a signal to review its responsibilities and
    consider splitting it.
-   A file exceeding roughly 800 lines requires an explicit reason and a
    review of whether it should be divided.
-   Do not split files mechanically just to meet a line limit. Split by
    responsibility and cohesion.
-   Keep related functionality together, but separate unrelated
    responsibilities.
-   Avoid circular imports. If two modules depend on each other,
    reconsider the boundaries or introduce a shared interface/data
    module.

Suggested organization:

``` text
engine/
├── generation/
│   ├── random_sampling.py
│   └── poisson_sampling.py
├── spatial/
│   ├── neighbor_search.py
│   └── clustering.py
├── geometry/
│   ├── boundaries.py
│   ├── triangulation.py
│   └── smoothing.py
└── pipeline/
    └── processing_pipeline.py
```

Do not create a separate file for every tiny function. Group code by a
clear, cohesive responsibility.

## 3. Functions and methods

-   A function should perform one clear task.
-   Keep functions short enough to understand without mentally
    simulating a large block of code.
-   As a guideline, review functions longer than about 40--60 lines.
-   Avoid deeply nested conditionals and loops. Prefer early returns,
    guard clauses and small helper functions.
-   Avoid functions with many unrelated parameters. Use a configuration
    object when a group of settings belongs together.
-   Do not use boolean flags that make one function perform several
    unrelated behaviors.
-   Return clear results. Avoid modifying global state.
-   Keep input validation close to the function boundary.
-   Use descriptive names that explain intent.

Bad:

``` python
def process(data, x, y, mode, flag):
    # many unrelated operations
    ...
```

Better:

``` python
def find_neighbors(point_set, search_radius):
    ...

def build_candidate_edges(point_set, neighbor_settings):
    ...
```

The examples are illustrative; choose names that match the actual
feature.

## 4. Classes and responsibility

-   Use a class when it represents a meaningful object with state or a
    cohesive interface.
-   Do not create classes merely to wrap a few unrelated functions.
-   Follow the Single Responsibility Principle: a class should have one
    primary reason to change.
-   Keep UI classes separate from geometry and algorithm classes.
-   Avoid giant manager, controller or utility classes that become
    dumping grounds.
-   Prefer composition over complicated inheritance hierarchies.
-   Keep public interfaces small and intentional.
-   Make dependencies explicit through constructor arguments or function
    parameters.

For PointArt Engine: - Point data models should not render UI. -
Geometry algorithms should not read buttons or widgets. - UI components
should call engine services rather than contain geometry algorithms. -
Exporters should convert defined scene/geometry data into output
formats, not perform the entire processing pipeline.

## 5. Naming and readability

-   Use descriptive `snake_case` for Python variables and functions.
-   Use `PascalCase` for Python classes.
-   Use `UPPER_SNAKE_CASE` for constants.
-   Avoid unclear abbreviations and single-letter names except for
    conventional mathematical coordinates or short local loops.
-   Name variables according to what they represent, not their temporary
    implementation.
-   Use consistent terminology throughout the project. For example, do
    not use `dot`, `vertex` and `point` interchangeably if they
    represent different concepts.
-   Prefer explicit code over compressed one-liners.
-   Do not write multiple statements on one line.
-   Avoid clever comprehensions when a normal loop is clearer.
-   Add comments to explain why a non-obvious decision exists, not to
    repeat what the code already says.

## 6. Python quality standards

-   Follow PEP 8 style conventions.
-   Add type hints to public functions and important data structures.
-   Add docstrings to public modules, classes and functions.
-   Use `pathlib` for filesystem paths.
-   Use context managers for files and other managed resources.
-   Avoid wildcard imports.
-   Avoid mutable default arguments such as `items=[]`.
-   Avoid unexplained magic numbers. Use named constants or
    configuration values.
-   Use standard library functionality when it is sufficient; do not add
    a dependency without a reason.
-   Keep dependency versions recorded in the project dependency files.
-   Use dataclasses or other suitable structured types for clear data
    models.
-   Use NumPy vectorized operations for bulk numerical work where they
    improve clarity and performance, but do not make expressions
    unreadable.

## 7. Error handling and debugging

-   Handle errors at the layer that has enough context to respond
    correctly.
-   Raise specific, meaningful exceptions.
-   Never silently swallow exceptions with broad `except: pass` blocks.
-   Do not use exceptions as normal control flow when a clear condition
    can be checked.
-   Include useful context in error messages without exposing secrets or
    sensitive data.
-   Do not return fake success values when an operation fails.
-   Log unexpected failures with enough context to diagnose them.
-   Do not leave temporary debug prints in production code; use the
    project's logging approach.
-   Do not hide errors by adding arbitrary retries, default values or
    fallback behavior without understanding the failure.
-   When fixing a bug, reproduce it with a test where practical.

Bad:

``` python
try:
    build_geometry(points)
except Exception:
    pass
```

Better:

``` python
try:
    geometry = build_geometry(points)
except GeometryError:
    logger.exception("Failed to build geometry from the supplied point set.")
    raise
```

Use exception types appropriate to the actual implementation.

## 8. Testing requirements

-   Add tests for new algorithms and important behavior.
-   Add regression tests for bugs that are fixed.
-   Test normal inputs, edge cases and invalid inputs.
-   Test empty point sets, one-point inputs, duplicate points, collinear
    points, disconnected regions and degenerate polygons where relevant.
-   Keep tests independent and repeatable.
-   Do not make tests depend on execution order.
-   Use deterministic random seeds in tests involving sampling.
-   Do not change or delete a failing test just to make the test suite
    pass. Understand whether the test or implementation is wrong.
-   Run relevant tests after changes and the full test suite when
    practical.
-   Never claim tests passed unless they were actually executed.

For geometry code, include small known examples where the expected
output can be checked precisely.

## 9. Architecture and dependency rules

-   Keep the core engine independent of the desktop GUI.
-   Keep algorithms independent of file dialogs, widgets and rendering
    state.
-   Avoid circular dependencies.
-   Avoid importing optional ML or 3D packages from modules that do not
    need them.
-   Load heavy models lazily when required.
-   Keep external libraries behind small interfaces where replacement
    may be useful.
-   Do not make every module depend on a global application object.
-   Pass required data and services explicitly.
-   Keep configuration separate from algorithm implementation.
-   Avoid global mutable state.

## 10. Data integrity and non-destructive processing

These rules are especially important for a point and geometry
application:

-   Never overwrite original input points during processing.
-   Treat input data as immutable where practical.
-   Store generated, filtered, clustered and simplified point sets as
    distinct derived results.
-   Preserve stable point IDs when relationships need to survive
    transformations.
-   Document coordinate conventions, including image coordinates where Y
    commonly increases downward.
-   Validate array shape, numeric type and finite coordinate values.
-   Keep geometry, style and rendering state separate.
-   Record important processing parameters so a result can be
    reproduced.
-   Do not silently discard points or geometry. Report what was removed
    and why when that information matters.

## 11. Extensibility and feature development

Every new feature must fit into the existing architecture.

Before implementing a feature:

1.  Identify the responsible module.
2.  Inspect existing interfaces and related code.
3.  Decide whether the feature extends an existing component or needs a
    new component.
4.  Define its input and output data.
5.  Identify failure cases and tests.
6.  Check whether the change affects other modules or saved project
    data.

When implementing:

-   Prefer adding a focused module or method over expanding a giant
    class.
-   Reuse stable shared functionality rather than duplicating code.
-   Avoid hardcoding object-specific behavior inside the general
    geometry engine.
-   Keep object-specific rules in appropriate object or recognition
    modules.
-   Keep new dependencies optional unless they are essential.
-   Maintain backward compatibility where practical.
-   If a breaking change is necessary, document it and update affected
    tests and documentation.

## 12. GUI-specific rules

-   Keep PySide6 widgets focused on presentation and user interaction.
-   Do not put geometry algorithms inside button-click handlers.
-   Keep long-running processing off the UI thread.
-   Send results back to the UI through clear signals or controlled
    interfaces.
-   Avoid direct manipulation of internal widget state from unrelated
    modules.
-   Separate canvas display objects from the underlying geometry data.
-   Ensure the UI remains responsive during processing.
-   Make errors visible to the user in a useful, non-technical form
    while retaining diagnostic details in logs.

## 13. Performance rules

-   First make the algorithm correct and measurable.
-   Profile before optimizing.
-   Avoid unnecessary repeated distance calculations.
-   Use spatial indexes such as KD-Trees for suitable neighbor queries.
-   Prefer vectorized numerical operations when appropriate.
-   Avoid copying large arrays without a reason.
-   Do not introduce multiprocessing, GPU code or C++ extensions without
    measured need.
-   Keep performance improvements covered by correctness tests.
-   Record benchmark input sizes and conditions so comparisons are
    meaningful.

## 14. Documentation rules

-   Update documentation when behavior, architecture, dependencies or
    setup steps change.
-   Document public interfaces and non-obvious algorithm parameters.
-   Include a small usage example for new reusable modules where useful.
-   Explain important architectural decisions and trade-offs.
-   Do not leave outdated instructions after changing the
    implementation.
-   Keep `work_log.md` updated with meaningful progress, decisions,
    tests and known issues.

## 15. AI coding assistant workflow

AI coding assistants must follow this workflow for every meaningful
coding task.

### Before coding

1.  Read the relevant project documentation.
2.  Inspect the current implementation and related tests.
3.  State the intended change and the files likely to be affected.
4.  Identify dependencies and compatibility concerns.
5.  Ask a question only if a missing decision blocks safe
    implementation.

### During coding

1.  Make small, focused changes.
2.  Follow existing naming and architecture conventions.
3.  Avoid unrelated refactoring.
4.  Do not duplicate existing functionality.
5.  Add tests alongside the implementation.
6.  Keep code readable and modular.
7.  Do not replace real functionality with placeholders while claiming
    the feature is complete.

### After coding

1.  Run relevant tests, linting or type checks available in the project.
2.  Inspect the diff for accidental changes.
3.  Fix regressions introduced by the change.
4.  Update documentation and `work_log.md`.
5.  Report changed files, commands run, actual test results and known
    limitations.

If a test cannot be run, state that clearly. Never invent test results.

## 16. Code review checklist

Before considering a task complete, check:

-   [ ] Does every changed module have a clear responsibility?
-   [ ] Are functions and classes understandable and appropriately
    sized?
-   [ ] Are names descriptive and consistent?
-   [ ] Is the code free of unnecessary one-liners and dense
    expressions?
-   [ ] Are errors handled explicitly?
-   [ ] Are original input data and point sets preserved?
-   [ ] Are dependencies justified?
-   [ ] Are tests included for new behavior and fixed bugs?
-   [ ] Are edge cases considered?
-   [ ] Is the GUI separated from core algorithms?
-   [ ] Is documentation updated?
-   [ ] Were tests actually run and results reported?
-   [ ] Can another developer extend or debug this feature without
    rewriting unrelated code?

A task is not complete merely because it works once. It is complete when
it is understandable, tested to an appropriate level, integrated cleanly
and maintainable.

------------------------------------------------------------------------

## Final rule

**Write code that is easy to read, easy to test, easy to debug, easy to
extend and easy to maintain.**

Professional code is not measured by how short or clever it looks. It is
measured by how reliably and clearly it solves the problem over time.
