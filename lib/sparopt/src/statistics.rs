use crate::algebra::{Expression, GraphPattern};
use crate::optimizer::{constants_of_variable, has_closure, with_constant};
use oxrdf::NamedNode;
use spargebra::algebra::PropertyPathExpression;
use spargebra::term::{GroundTermPattern, NamedNodePattern};
use std::collections::{HashMap, HashSet};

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

/// How the order of the joins is chosen
///
/// No estimate is right for each query: with different strategies, the evaluations of a query may
/// run beside each other until the first of them ends.
#[derive(Eq, PartialEq, Debug, Clone, Copy, Default)]
pub enum JoinStrategy {
    /// By the least cost for the mean sizes
    #[default]
    Cheapest,
    /// By the least cost, for the values of variables that are in many quads
    Careful,
    /// One pattern after the other from the smallest one, each looked up for each solution before it
    Lookups,
}

/// The statistics of the quad patterns of a query in its dataset, by their constants
///
/// Without the ones of a quad pattern the optimizer takes an estimate that is the same for each dataset.
#[derive(Debug, Clone, Default)]
pub struct Statistics {
    patterns: HashMap<QuadPatternConstants, QuadPatternStatistics>,
    paths: HashMap<PathConstants, QuadPatternStatistics>,
    strategy: JoinStrategy,
}

impl Statistics {
    #[must_use]
    pub fn with_strategy(mut self, strategy: JoinStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    pub(crate) fn strategy(&self) -> JoinStrategy {
        self.strategy
    }

    pub fn insert(&mut self, pattern: QuadPatternConstants, statistics: QuadPatternStatistics) {
        self.patterns.insert(pattern, statistics);
    }

    pub(crate) fn get(&self, pattern: &QuadPatternConstants) -> Option<QuadPatternStatistics> {
        self.patterns.get(pattern).copied()
    }

    pub fn insert_path(&mut self, path: PathConstants, statistics: QuadPatternStatistics) {
        self.paths.insert(path, statistics);
    }

    pub(crate) fn get_path(&self, path: &PathConstants) -> Option<QuadPatternStatistics> {
        self.paths.get(path).copied()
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
