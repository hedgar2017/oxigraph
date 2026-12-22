use crate::algebra::{Expression, GraphPattern};
use crate::optimizer::{constants_of_variable, has_closure, with_constant, with_filters_pushed};
use crate::type_inference::{VariableType, VariableTypes};
use oxrdf::{NamedNode, Variable};
use spargebra::algebra::PropertyPathExpression;
use spargebra::term::{GroundTermPattern, NamedNodePattern};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// The constants of a quad pattern: its subject, its predicate and its object, `None` for a variable,
/// and whether it is on named graphs
#[derive(Eq, PartialEq, Debug, Clone, Hash)]
pub struct QuadPatternConstants {
    pub subject: Option<GroundTermPattern>,
    pub predicate: Option<NamedNode>,
    pub object: Option<GroundTermPattern>,
    pub named_graph: bool,
}

impl QuadPatternConstants {
    pub(crate) fn new(
        subject: &GroundTermPattern,
        predicate: &NamedNodePattern,
        object: &GroundTermPattern,
        named_graph: bool,
    ) -> Self {
        Self {
            subject: constant(subject),
            predicate: match predicate {
                NamedNodePattern::NamedNode(predicate) => Some(predicate.clone()),
                NamedNodePattern::Variable(_) => None,
            },
            object: constant(object),
            named_graph,
        }
    }
}

pub(crate) fn constant(term: &GroundTermPattern) -> Option<GroundTermPattern> {
    match term {
        GroundTermPattern::NamedNode(_) | GroundTermPattern::Literal(_) => Some(term.clone()),
        _ => None,
    }
}

/// The constants of a property path with a part of any length: its two ends, `None` for a variable,
/// the path, and whether it is on named graphs
#[derive(Eq, PartialEq, Debug, Clone, Hash)]
pub struct PathConstants {
    pub subject: Option<GroundTermPattern>,
    pub path: PropertyPathExpression,
    pub object: Option<GroundTermPattern>,
    pub named_graph: bool,
}

impl PathConstants {
    pub(crate) fn new(
        subject: &GroundTermPattern,
        path: &PropertyPathExpression,
        object: &GroundTermPattern,
        named_graph: bool,
    ) -> Self {
        Self {
            subject: constant(subject),
            path: path.clone(),
            object: constant(object),
            named_graph,
        }
    }
}

/// The sizes of the solutions of a quad pattern or of a property path
#[derive(Eq, PartialEq, Debug, Clone, Copy)]
pub struct QuadPatternStatistics {
    /// The count of the quads, `None` for more quads than were counted
    pub size: Option<usize>,
    /// The mean count of the quads of one of the subjects
    pub per_subject: usize,
    /// The mean count of the quads of one of the objects
    pub per_object: usize,
    /// The mean count of the quads of the subject of one of the quads: more than `per_subject` if
    /// some subjects have more quads than others
    pub per_subject_of_quad: usize,
    /// The mean count of the quads of the object of one of the quads
    pub per_object_of_quad: usize,
}

/// Some solutions of a part of a query
#[derive(Clone, Copy, Eq, PartialEq, Debug)]
pub struct SolutionSample {
    /// Which ones they are for the sampler
    pub index: usize,
    /// Their count, the first ones of the sampler for less than all of them
    pub len: usize,
}

/// Some solutions of a pattern
pub struct SampledSolutions {
    pub sample: SolutionSample,
    /// The mean count of the solutions for one solution of the input
    pub mean: f64,
    /// Whether all the solutions were counted
    pub is_whole: bool,
    /// Whether the count ended at the limit of the quads
    pub is_cut: bool,
    /// The mean count of the look ups and of the quads that the evaluation read for one solution of
    /// the input, after the first ones: what it keeps of them is read only once
    pub read: f64,
}

/// The evaluation of parts of a query for a few solutions, to count them in place of an estimate
pub trait SolutionSampler {
    /// Some solutions of a pattern for each solution of `input`, or without one. `None` if it reads
    /// more than `limit` quads or has an error.
    fn solutions(
        &self,
        input: Option<&SolutionSample>,
        pattern: &GraphPattern,
        limit: usize,
    ) -> Option<SampledSolutions>;

    /// The count of the quads that were read for all the solutions so far
    fn read(&self) -> usize;

    /// The solutions for which a filter is true
    fn filtered(&self, solutions: &SolutionSample, filter: &Expression) -> Option<SolutionSample>;

    /// A few of the solutions
    fn few(&self, solutions: &SolutionSample) -> SolutionSample;
}

/// The statistics of the quad patterns of a query in its dataset, by their constants
///
/// Without the ones of a quad pattern the optimizer takes an estimate that is the same for each dataset.
#[derive(Clone, Default)]
pub struct Statistics<'a> {
    patterns: Rc<HashMap<QuadPatternConstants, QuadPatternStatistics>>,
    paths: Rc<HashMap<PathConstants, QuadPatternStatistics>>,
    sampler: Option<&'a dyn SolutionSampler>,
    /// Solutions for each of which the pattern is evaluated, `None` for a pattern on its own
    input: Option<SolutionSample>,
    /// The counts of the solutions and the costs of the joins that are already planned
    planned: Rc<RefCell<HashMap<PlannedJoin, (f64, f64)>>>,
}

/// A join and its variables that have a value before it
type PlannedJoin = (GraphPattern, Vec<Variable>);

/// The variables of a pattern that have a value before it
fn known_variables(pattern: &GraphPattern, input_types: &VariableTypes) -> Vec<Variable> {
    let mut variables = Vec::new();
    pattern.lookup_used_variables(&mut |variable| {
        if input_types.get(variable) != VariableType::UNDEF && !variables.contains(variable) {
            variables.push(variable.clone());
        }
    });
    variables
}

impl<'a> Statistics<'a> {
    /// The most quads that are read for the solutions before a part
    const QUADS_OF_INPUT: usize = 20_000;

    pub fn insert(&mut self, pattern: QuadPatternConstants, statistics: QuadPatternStatistics) {
        Rc::make_mut(&mut self.patterns).insert(pattern, statistics);
    }

    pub(crate) fn get(&self, pattern: &QuadPatternConstants) -> Option<QuadPatternStatistics> {
        self.patterns.get(pattern).copied()
    }

    pub fn insert_path(&mut self, path: PathConstants, statistics: QuadPatternStatistics) {
        Rc::make_mut(&mut self.paths).insert(path, statistics);
    }

    pub(crate) fn get_path(&self, path: &PathConstants) -> Option<QuadPatternStatistics> {
        self.paths.get(path).copied()
    }

    /// The count of the solutions and the cost of a join that is already planned
    pub(crate) fn planned(
        &self,
        pattern: &GraphPattern,
        input_types: &VariableTypes,
    ) -> Option<(f64, f64)> {
        if self.is_empty()
            || matches!(
                pattern,
                GraphPattern::QuadPattern { .. }
                    | GraphPattern::Path { .. }
                    | GraphPattern::Values { .. }
            )
        {
            return None;
        }
        let planned = self.planned.borrow();
        if planned.is_empty() {
            return None;
        }
        planned
            .get(&(pattern.clone(), known_variables(pattern, input_types)))
            .copied()
    }

    pub(crate) fn insert_planned(
        &self,
        pattern: &GraphPattern,
        input_types: &VariableTypes,
        rows: f64,
        cost: f64,
    ) {
        if !self.is_empty() {
            self.planned.borrow_mut().insert(
                (pattern.clone(), known_variables(pattern, input_types)),
                (rows, cost),
            );
        }
    }

    /// Whether there is none: then there is no cost of a join to compare
    pub(crate) fn is_empty(&self) -> bool {
        self.patterns.is_empty() && self.paths.is_empty()
    }

    #[must_use]
    pub fn with_sampler(mut self, sampler: &'a dyn SolutionSampler) -> Self {
        self.sampler = Some(sampler);
        self
    }

    pub(crate) fn sampler(&self) -> Option<&'a dyn SolutionSampler> {
        self.sampler
    }

    pub(crate) fn input(&self) -> Option<&SolutionSample> {
        self.input.as_ref()
    }

    /// The statistics without the counts for some solutions
    pub(crate) fn without_sampler(&self) -> Self {
        Self {
            sampler: None,
            input: None,
            ..self.clone()
        }
    }

    /// The statistics for a pattern that is evaluated for each of these solutions
    pub(crate) fn with_input(&self, input: SolutionSample) -> Self {
        Self {
            input: Some(input),
            ..self.clone()
        }
    }

    /// The statistics for a pattern that is evaluated for each solution of `pattern`
    pub(crate) fn after(&self, pattern: &GraphPattern, input_types: &VariableTypes) -> Self {
        let input = self.sampler.and_then(|sampler| {
            let pattern = &with_filters_pushed(pattern, input_types);
            let solutions = sampler
                .solutions(self.input.as_ref(), pattern, Self::QUADS_OF_INPUT)?
                .sample;
            (solutions.len > 0).then(|| sampler.few(&solutions))
        });
        Self {
            // Without some solutions there is nothing to count
            sampler: self.sampler.filter(|_| input.is_some()),
            input,
            ..self.clone()
        }
    }

    /// The quad patterns and the property paths of `pattern` whose statistics the optimizer takes
    pub fn patterns_of(
        pattern: &GraphPattern,
    ) -> (HashSet<QuadPatternConstants>, HashSet<PathConstants>) {
        let mut patterns = Patterns::default();
        add_pattern(pattern, &mut patterns);
        (patterns.quads, patterns.paths)
    }
}

#[derive(Default)]
struct Patterns {
    quads: HashSet<QuadPatternConstants>,
    paths: HashSet<PathConstants>,
}

/// Adds the quad patterns with each constant that a filter gives to one of their variables
fn add_filtered(pattern: &GraphPattern, filter: &Expression, patterns: &mut Patterns) {
    /// The most constants of a variable
    const CONSTANTS: usize = 32;
    match pattern {
        GraphPattern::Join { left, right, .. } => {
            add_filtered(left, filter, patterns);
            add_filtered(right, filter, patterns);
        }
        GraphPattern::Filter { inner, .. } => add_filtered(inner, filter, patterns),
        GraphPattern::QuadPattern { .. } => {
            let filters = match filter {
                Expression::And(filters) => filters.as_slice(),
                single => std::slice::from_ref(single),
            };
            for (variable, constants) in filters.iter().filter_map(constants_of_variable) {
                if constants.len() > CONSTANTS {
                    continue;
                }
                let mut has_variable = false;
                pattern.lookup_used_variables(&mut |v| has_variable |= v == variable);
                if has_variable {
                    for constant in &constants {
                        if let Some(pattern) = with_constant(pattern, variable, constant) {
                            add_pattern(&pattern, patterns);
                        }
                    }
                }
            }
        }
        _ => (),
    }
}

fn add_pattern(pattern: &GraphPattern, patterns: &mut Patterns) {
    match pattern {
        GraphPattern::QuadPattern {
            subject,
            predicate,
            object,
            graph_name,
        } => {
            patterns.quads.insert(QuadPatternConstants::new(
                subject,
                predicate,
                object,
                graph_name.is_some(),
            ));
        }
        GraphPattern::Path {
            subject,
            path,
            object,
            graph_name,
        } if has_closure(path) => {
            patterns.paths.insert(PathConstants::new(
                subject,
                path,
                object,
                graph_name.is_some(),
            ));
        }
        GraphPattern::Path {
            subject,
            path,
            object,
            graph_name,
        } => add_path(
            constant(subject),
            path,
            constant(object),
            graph_name.is_some(),
            patterns,
        ),
        GraphPattern::Graph { .. } | GraphPattern::Values { .. } | GraphPattern::Service { .. } => {
        }
        GraphPattern::Join { left, right, .. } | GraphPattern::Minus { left, right, .. } => {
            add_pattern(left, patterns);
            add_pattern(right, patterns);
        }
        #[cfg(feature = "sep-0006")]
        GraphPattern::Lateral { left, right } => {
            add_pattern(left, patterns);
            add_pattern(right, patterns);
        }
        GraphPattern::LeftJoin {
            left,
            right,
            expression,
            ..
        } => {
            add_pattern(left, patterns);
            add_pattern(right, patterns);
            expression.visit_exists(&mut |inner| add_pattern(inner, patterns));
        }
        GraphPattern::Filter { inner, expression } => {
            add_pattern(inner, patterns);
            add_filtered(inner, expression, patterns);
            expression.visit_exists(&mut |inner| add_pattern(inner, patterns));
        }
        GraphPattern::Extend {
            inner, expression, ..
        } => {
            add_pattern(inner, patterns);
            expression.visit_exists(&mut |inner| add_pattern(inner, patterns));
        }
        GraphPattern::Union { inner } => {
            for inner in inner {
                add_pattern(inner, patterns);
            }
        }
        GraphPattern::OrderBy { inner, .. }
        | GraphPattern::Project { inner, .. }
        | GraphPattern::Distinct { inner }
        | GraphPattern::Reduced { inner }
        | GraphPattern::Slice { inner, .. }
        | GraphPattern::Group { inner, .. } => add_pattern(inner, patterns),
    }
}

fn add_path(
    start: Option<GroundTermPattern>,
    path: &PropertyPathExpression,
    end: Option<GroundTermPattern>,
    named_graph: bool,
    patterns: &mut Patterns,
) {
    match path {
        PropertyPathExpression::NamedNode(predicate) => {
            patterns.quads.insert(QuadPatternConstants {
                subject: start,
                predicate: Some(predicate.clone()),
                object: end,
                named_graph,
            });
        }
        PropertyPathExpression::Reverse(path) => add_path(end, path, start, named_graph, patterns),
        PropertyPathExpression::Sequence(a, b) => {
            add_path(start, a, None, named_graph, patterns);
            add_path(None, b, end, named_graph, patterns);
        }
        PropertyPathExpression::Alternative(a, b) => {
            add_path(start.clone(), a, end.clone(), named_graph, patterns);
            add_path(start, b, end, named_graph, patterns);
        }
        PropertyPathExpression::ZeroOrMore(path)
        | PropertyPathExpression::OneOrMore(path)
        | PropertyPathExpression::ZeroOrOne(path) => {
            add_path(start, path, None, named_graph, patterns);
            add_path(None, path, end, named_graph, patterns);
            add_path(None, path, None, named_graph, patterns);
        }
        PropertyPathExpression::NegatedPropertySet(_) => {
            patterns.quads.insert(QuadPatternConstants {
                subject: start,
                predicate: None,
                object: end,
                named_graph,
            });
        }
    }
}
