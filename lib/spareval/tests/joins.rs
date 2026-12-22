//! The planned joins give the solutions of the evaluation without any optimization.

#![cfg(test)]
#![allow(clippy::panic_in_result_fn)]

use oxrdf::{Dataset, GraphName, Literal, NamedNode, NamedOrBlankNode, Quad, Term};
use spareval::{CancellationToken, QueryEvaluator, QueryResults};
use spargebra::SparqlParser;
use std::error::Error;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

const PREFIXES: &str =
    "PREFIX ex: <http://example.com/> PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> ";

fn ex(name: &str) -> NamedNode {
    NamedNode::new_unchecked(format!("http://example.com/{name}"))
}

/// Shops in towns in countries, with names in different cases, classes with a cycle, lists and prices
/// with several datatypes
fn dataset() -> Dataset {
    let mut dataset = Dataset::new();
    let mut add = |s: NamedNode, p: &str, o: Term| {
        let p = p.strip_prefix("rdf:").map_or_else(
            || ex(p),
            |p| NamedNode::new_unchecked(format!("http://www.w3.org/1999/02/22-rdf-syntax-ns#{p}")),
        );
        dataset.insert(&Quad::new(
            NamedOrBlankNode::from(s),
            p,
            o,
            GraphName::DefaultGraph,
        ));
    };
    for (class, parent) in [
        ("Cafe", "Shop"),
        ("Bar", "Shop"),
        ("Shop", "Facility"),
        ("Facility", "Thing"),
        ("Thing", "Facility"),
        ("Church", "Building"),
    ] {
        add(ex(class), "sub", ex(parent).into());
    }
    add(ex("Cafe"), "disjoint", ex("Bar").into());
    add(ex("Church"), "disjoint", ex("Shop").into());
    for i in 0..60 {
        let shop = ex(&format!("shop{i}"));
        let name = format!("Name {}", i % 7);
        let name = if i % 4 < 2 { name } else { name.to_uppercase() };
        add(shop.clone(), "name", Literal::from(name).into());
        add(shop.clone(), "in", ex(&format!("town{}", i % 5)).into());
        add(
            shop.clone(),
            "rdf:type",
            ex(["Cafe", "Bar", "Shop", "Church"][i % 4]).into(),
        );
        if i % 6 == 0 {
            add(shop.clone(), "rdf:type", ex("Church").into());
        }
        let price: Literal = match i % 4 {
            0 => Literal::from(i64::try_from(i / 4).unwrap()),
            1 => Literal::from(f64::from(u32::try_from(i / 4).unwrap())),
            2 => Literal::new_typed_literal(
                format!("{}.0", i / 4),
                NamedNode::new_unchecked("http://www.w3.org/2001/XMLSchema#decimal"),
            ),
            _ => Literal::new_language_tagged_literal_unchecked("none", "en"),
        };
        add(shop.clone(), "price", price.into());
        if i % 3 != 0 {
            add(
                shop.clone(),
                "next",
                ex(&format!("shop{}", (i * 7) % 60)).into(),
            );
        }
        // The list of three shops
        for j in 0..3 {
            let cell = ex(&format!("cell{i}-{j}"));
            if j == 0 {
                add(shop.clone(), "list", cell.clone().into());
            }
            add(
                cell.clone(),
                "rdf:first",
                ex(&format!("shop{}", (i + j * 11) % 60)).into(),
            );
            let rest = if j == 2 {
                NamedNode::new_unchecked("http://www.w3.org/1999/02/22-rdf-syntax-ns#nil")
            } else {
                ex(&format!("cell{i}-{}", j + 1))
            };
            add(cell, "rdf:rest", rest.into());
        }
    }
    for i in 0..5 {
        add(
            ex(&format!("town{i}")),
            "in",
            ex(&format!("country{}", i % 2)).into(),
        );
        add(
            ex(&format!("town{i}")),
            "name",
            Literal::from(format!("name {i}")).into(),
        );
    }
    dataset
}

const QUERIES: &[&str] = &[
    // Closures from many starts and to many ends, also with a cycle
    "SELECT ?s ?c WHERE { ?s a/ex:sub* ?c }",
    "SELECT ?s WHERE { ?s a/ex:sub+ ex:Facility }",
    "SELECT ?s ?t WHERE { ?s ex:next+ ?t . ?t ex:next* ?s }",
    "SELECT ?s ?first ?second WHERE { ?s a/ex:sub* ?first , ?second . ?first ex:disjoint ?second }",
    "SELECT ?a ?b WHERE { ?a (ex:next|^ex:next)* ?b . ?a a ex:Bar ; ex:in ex:town1 }",
    "SELECT ?s ?m WHERE { ?s ex:list/rdf:rest*/rdf:first ?m . ?m a ex:Church }",
    "SELECT ?s ?t WHERE { VALUES ?s { ex:shop1 ex:none } ?s ex:next* ?t }",
    // Equalities of computed values
    "SELECT ?a ?b WHERE { ?a a ex:Cafe ; ex:name ?n . ?b a ex:Shop ; ex:name ?m . FILTER(LCASE(?n) = LCASE(?m)) }",
    "SELECT ?a ?b WHERE { ?a a ex:Cafe ; ex:price ?n . ?b a ex:Shop ; ex:price ?m . FILTER(?n = ?m) }",
    "SELECT ?a ?b WHERE { ?a a ex:Cafe ; ex:price ?n . ?b a ex:Bar ; ex:price ?m . FILTER(?n + 1 = ?m) }",
    "SELECT ?a ?b WHERE { { SELECT ?a (LCASE(?n) AS ?k) WHERE { ?a a ex:Cafe ; ex:name ?n } } ?b ex:in ex:country1 ; ex:name ?m . FILTER(LCASE(?m) = ?k) }",
    "SELECT ?a ?b WHERE { ?a a ex:Cafe . OPTIONAL { ?a ex:next/ex:name ?n } ?b a ex:Bar ; ex:name ?m . FILTER(?n = ?m) }",
    "SELECT ?a ?b WHERE { ?a a ex:Cafe ; ex:name ?n . ?b a ex:Bar ; ex:name ?m . FILTER(sameTerm(?n, ?m)) }",
    // Halves with one and with two variables in common
    "SELECT ?a ?b WHERE { ?a ex:in ?t ; a ?x ; ex:name ?n . ?x ex:sub* ex:Shop . ?b ex:in ?t ; a ?y ; ex:name ?m . ?y ex:sub* ex:Shop . FILTER(STR(?a) < STR(?b) && STRSTARTS(LCASE(?m), LCASE(?n))) }",
    "SELECT ?a ?b WHERE { ?a ex:in ?t ; a ?x ; ex:name ?n . ?x ex:sub* ex:Shop . ?b ex:in ?t ; a ?y ; ex:name ?n . ?y ex:sub* ex:Shop . FILTER(?a != ?b) }",
    // Constants of a variable
    "SELECT ?s ?p ?o WHERE { ?s ?p ?o . FILTER(?p IN (ex:in, ex:next, ex:in)) ?s a ex:Church }",
    "SELECT ?s ?t WHERE { ?s a ?t . FILTER(?t = ex:Cafe || ?t = ex:none) }",
    "SELECT ?s ?o WHERE { ?s ex:price ?o . FILTER(?o IN (1, 2.0, 3)) }",
    // A variable with a value in only some of the solutions of a part
    "SELECT ?c ?e ?x ?y WHERE { VALUES ?c { ex:Cafe ex:Church } VALUES ?e { ex:Bar ex:Thing } { ?c ex:sub* ?x } UNION { ?e ex:sub* ?x } ?x ex:disjoint ?y . { ?c ex:sub* ?y } UNION { ?e ex:sub* ?y } }",
    "SELECT ?s ?t ?x WHERE { ?s a ex:Cafe ; ex:in ex:town1 . { ?s ex:next ?x } UNION { ?t ex:next ?x } VALUES ?t { ex:shop1 ex:shop2 } }",
    "SELECT ?s ?x ?y WHERE { { ?s a ex:Bar OPTIONAL { ?s ex:next ?x } } { ?y a ex:Church OPTIONAL { ?y ex:next ?x } } }",
    "SELECT ?s ?x WHERE { VALUES (?s ?x) { (ex:shop1 UNDEF) (UNDEF ex:shop2) (ex:shop3 ex:shop4) } { ?s ex:next ?z } UNION { ?x ex:next ?z } }",
    // Values that are computed in a part of a join
    "SELECT ?a ?b ?k WHERE { ?a a ex:Cafe ; ex:name ?n . BIND(LCASE(?n) AS ?j) ?b a ex:Church ; ex:name ?m . BIND(LCASE(STR(?m)) AS ?k) FILTER(CONTAINS(?k, ?j)) }",
    "SELECT ?a ?x ?k WHERE { ?a a ex:Cafe OPTIONAL { ?a ex:next ?x . ?x ex:price ?p } BIND(?p + 1 AS ?k) }",
    "SELECT ?a ?x ?k ?l WHERE { ?a a ex:Cafe ; ex:price ?q OPTIONAL { ?a ex:next ?x . ?x ex:price ?p } BIND(?q + 1 AS ?k) BIND(?k + 1 AS ?l) }",
    "SELECT ?a ?k WHERE { { SELECT ?a ?n WHERE { ?a a ex:Bar ; ex:name ?n } } ?a ex:in ?t . ?t ex:name ?m . BIND(CONCAT(?n, ?m) AS ?k) }",
    // A variable of a solution before that is not in the scope of a nested group
    "SELECT ?s ?x ?y WHERE { ?s a ex:Cafe OPTIONAL { ?s ex:next ?x OPTIONAL { ?y a ex:Bar BIND(STR(?s) AS ?k) FILTER(!BOUND(?k)) } } }",
    // Filters of values that a part may not have
    "SELECT ?a ?k ?x WHERE { ?a a ex:Cafe ; ex:price ?q . BIND(?q + 1 AS ?k) OPTIONAL { ?a ex:next ?x } FILTER(!BOUND(?k) || ?k > 5) }",
    "SELECT ?a ?x ?y WHERE { ?a a ex:Bar OPTIONAL { ?a ex:next ?x } OPTIONAL { ?x ex:next ?y } FILTER(!BOUND(?x) || ?x != ex:shop1) }",
    "SELECT ?a ?x ?y WHERE { ?a a ex:Bar OPTIONAL { ?a ex:next ?x } OPTIONAL { ?a ex:in ?x } FILTER(!BOUND(?x) || ?x != ex:town1) FILTER NOT EXISTS { ?x ex:next ?y . ?y a ex:Church } }",
    // The same `EXISTS` for many solutions
    "SELECT ?s ?t WHERE { ?s ex:in ?t . FILTER EXISTS { ?x ex:in ?t ; a ex:Church ; ex:next ?y } }",
    "SELECT ?s ?t WHERE { ?s ex:in ?t . FILTER NOT EXISTS { { SELECT ?t (COUNT(?x) AS ?n) WHERE { ?x ex:in ?t } GROUP BY ?t } FILTER(?n > 12) } }",
    "SELECT ?s ?t ?n WHERE { ?s ex:in ?t OPTIONAL { ?s ex:next ?n } FILTER NOT EXISTS { ?n ex:in ?t } }",
    // Parts that are evaluated for each solution
    "SELECT ?s ?x WHERE { ?s ex:in ex:town1 . { ?s ex:next ?x } UNION { ?x ex:next ?s . ?x a ex:Cafe } UNION { ?s a ?c . ?x ex:disjoint ?c } }",
    "SELECT ?s ?x ?y WHERE { ?s a ex:Bar . OPTIONAL { ?s ex:next ?x . OPTIONAL { ?x ex:in ?t . ?t ex:in ?y } } }",
    "SELECT ?s WHERE { ?s ex:name ?n . FILTER NOT EXISTS { ?s ex:next ?x . { ?x a ex:Church } UNION { ?x a ?c . ?c ex:sub* ex:Shop } } }",
    "SELECT ?s ?x WHERE { ?s a ex:Cafe . OPTIONAL { ?s ex:next ?x } FILTER(!BOUND(?x) || NOT EXISTS { ?x a ?c . ?c ex:disjoint ?d }) }",
    "SELECT ?s WHERE { ?s a ex:Cafe MINUS { ?s ex:next ?x . ?x a/ex:sub* ex:Shop } }",
    "SELECT ?t (COUNT(DISTINCT ?s) AS ?n) WHERE { ?s ex:in ?t ; a/ex:sub* ex:Facility } GROUP BY ?t",
    "SELECT ?a ?b WHERE { ?a a ex:Church . ?b ex:in ex:country0 }",
    "SELECT ?s ?p ?o ?q WHERE { ?s ?p ?o . ?o ?q ex:country0 }",
    "SELECT ?s WHERE { ?s ?p ?o . ?s ex:in ex:town2 . FILTER(STR(?o) = \"Name 2\") }",
];

fn solutions(
    evaluator: &QueryEvaluator,
    query: &str,
    dataset: &Dataset,
) -> Result<Vec<String>, Box<dyn Error>> {
    let query = SparqlParser::new()
        .parse_query(&format!("{PREFIXES}{query}"))
        .map_err(|error| format!("{error}: {query}"))?;
    let QueryResults::Solutions(solutions) = evaluator.prepare(&query).execute(dataset)? else {
        return Err("not a SELECT query".into());
    };
    let mut solutions = solutions
        .map(|solution| {
            let mut values = solution?
                .iter()
                .map(|(variable, value)| format!("{variable} {value}"))
                .collect::<Vec<_>>();
            values.sort();
            Ok(values.join(" "))
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    solutions.sort();
    Ok(solutions)
}

#[test]
fn the_joins_give_the_solutions_without_optimizations() -> Result<(), Box<dyn Error>> {
    let dataset = dataset();
    for query in QUERIES {
        let expected = solutions(
            &QueryEvaluator::new().without_optimizations(),
            query,
            &dataset,
        )?;
        assert!(!expected.is_empty(), "No solution: {query}");
        for evaluator in [
            QueryEvaluator::new().with_dataset_statistics(),
            QueryEvaluator::new(),
        ] {
            assert_eq!(solutions(&evaluator, query, &dataset)?, expected, "{query}");
        }
    }
    Ok(())
}

/// A generator of pseudo-random numbers, the same ones for each seed
struct Numbers(u64);

impl Numbers {
    fn next(&mut self, end: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        usize::try_from(self.0 % u64::try_from(end).unwrap()).unwrap()
    }
}

/// A graph of any shape: some of its terms are in very many of its quads and others in one
fn any_dataset(numbers: &mut Numbers) -> Dataset {
    let mut dataset = Dataset::new();
    let terms = 20 + numbers.next(60);
    for _ in 0..(100 + numbers.next(500)) {
        let mut term = |is_object: bool| {
            // Half of the time one of only three terms
            let i = if numbers.next(2) == 0 {
                numbers.next(3)
            } else {
                numbers.next(terms)
            };
            if is_object && i % 5 == 4 {
                Term::from(Literal::from(if i % 2 == 0 {
                    format!("Value {}", i % 7)
                } else {
                    format!("value {}", i % 7)
                }))
            } else {
                ex(&format!("t{i}")).into()
            }
        };
        let (Term::NamedNode(subject), object) = (term(false), term(true)) else {
            continue;
        };
        let predicate = ex(["p", "q", "r", "s"][numbers.next(4)]);
        dataset.insert(&Quad::new(
            subject,
            predicate,
            object,
            GraphName::DefaultGraph,
        ));
    }
    dataset
}

/// A query of any shape on the terms of such a graph
fn any_query(numbers: &mut Numbers) -> String {
    fn pattern(numbers: &mut Numbers, depth: usize) -> String {
        const VARIABLES: [&str; 5] = ["?a", "?b", "?c", "?d", "?e"];
        const PATHS: [&str; 9] = [
            "ex:p",
            "ex:q",
            "ex:r",
            "ex:s",
            "ex:p*",
            "ex:q+",
            "(ex:p|ex:q)*",
            "ex:r/ex:s*",
            "^ex:s",
        ];
        let mut parts = Vec::new();
        for _ in 0..=numbers.next(3) {
            let subject = if numbers.next(8) == 0 {
                format!("ex:t{}", numbers.next(6))
            } else {
                VARIABLES[numbers.next(5)].to_owned()
            };
            let path = if numbers.next(12) == 0 {
                "?y"
            } else {
                PATHS[numbers.next(PATHS.len())]
            };
            let object = if numbers.next(6) == 0 {
                format!("ex:t{}", numbers.next(6))
            } else {
                VARIABLES[numbers.next(5)].to_owned()
            };
            parts.push(format!("{subject} {path} {object} ."));
        }
        for _ in 0..numbers.next(3) {
            let first = numbers.next(5);
            let a = VARIABLES[first];
            let b = VARIABLES[(first + 1 + numbers.next(4)) % 5];
            let i = numbers.next(6);
            let kind = numbers.next(if depth == 0 { 9 } else { 14 });
            parts.push(match kind {
                0 => format!("FILTER({a} != {b}) "),
                1 => format!("FILTER(LCASE(STR({a})) = LCASE(STR({b}))) "),
                2 => format!("FILTER({a} IN (ex:t{i}, ex:t{})) ", i + 1),
                3 => format!("FILTER(isIRI({a}) || {a} = {b}) "),
                4 => format!("VALUES {a} {{ ex:t{i} ex:t{} }} ", i + 1),
                5 => format!("FILTER(CONTAINS(STR({a}), \"{i}\")) "),
                6 => format!("FILTER(STR({a}) < STR({b})) "),
                7 | 8 => {
                    // A new variable, also of a value that some solutions do not have
                    let key = numbers.next(1_000_000);
                    let filter = if kind == 7 {
                        format!("CONTAINS(?k{key}, \"{i}\")")
                    } else {
                        format!("!BOUND(?k{key}) || ?k{key} < STR({b})")
                    };
                    format!("BIND(LCASE(STR({a})) AS ?k{key}) FILTER({filter}) ")
                }
                9 => format!("OPTIONAL {{ {} }} ", pattern(numbers, depth - 1)),
                10 => format!("FILTER NOT EXISTS {{ {} }} ", pattern(numbers, depth - 1)),
                11 => format!(
                    "{{ {} }} UNION {{ {} }} ",
                    pattern(numbers, depth - 1),
                    pattern(numbers, depth - 1)
                ),
                12 => format!("MINUS {{ {} }} ", pattern(numbers, depth - 1)),
                _ => format!(
                    "{{ SELECT DISTINCT {a} {b} WHERE {{ {} }} }} ",
                    pattern(numbers, depth - 1)
                ),
            });
        }
        parts.join(" ")
    }
    format!(
        "SELECT (COUNT(*) AS ?n) (COUNT(DISTINCT ?a) AS ?na) (COUNT(DISTINCT ?b) AS ?nb) (COUNT(DISTINCT ?c) AS ?nc) WHERE {{ {} }}",
        pattern(numbers, 2)
    )
}

#[test]
fn the_joins_of_any_query_on_any_graph_give_the_solutions_without_optimizations()
-> Result<(), Box<dyn Error>> {
    let number = |name: &str, default: u64| {
        std::env::var(name).map_or(default, |number| number.parse().unwrap())
    };
    // More of them, and other ones, by the environment
    let (first, count) = (number("FIRST_SEED", 1), number("SEEDS", 60));
    let mut compared = 0;
    for seed in first..first + count {
        let mut numbers = Numbers(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let dataset = any_dataset(&mut numbers);
        for _ in 0..4 {
            let query = any_query(&mut numbers);
            let Some(expected) = in_time(
                QueryEvaluator::new().without_optimizations(),
                &query,
                &dataset,
            ) else {
                continue; // Too many solutions to compare
            };
            let expected = expected?;
            compared += 1;
            for evaluator in [
                QueryEvaluator::new().with_dataset_statistics(),
                QueryEvaluator::new(),
            ] {
                assert_eq!(
                    solutions(&evaluator, &query, &dataset)?,
                    expected,
                    "seed {seed}: {query}"
                );
            }
        }
    }
    assert!(compared > count, "{compared}");
    Ok(())
}

/// The solutions, `None` if their evaluation takes too long
fn in_time(
    evaluator: QueryEvaluator,
    query: &str,
    dataset: &Dataset,
) -> Option<Result<Vec<String>, Box<dyn Error>>> {
    let token = CancellationToken::new();
    let evaluator = evaluator.with_cancellation_token(token.clone());
    let (sender, receiver) = channel::<()>();
    std::thread::scope(|scope| {
        let timer = token.clone();
        scope.spawn(move || {
            if receiver.recv_timeout(Duration::from_millis(200)) == Err(RecvTimeoutError::Timeout) {
                timer.cancel();
            }
        });
        let result = solutions(&evaluator, query, dataset);
        // The error of a cancelled `EXISTS` is not the one of the query
        let is_whole = !token.is_cancelled();
        drop(sender); // The evaluation is over
        is_whole.then_some(result)
    })
}
