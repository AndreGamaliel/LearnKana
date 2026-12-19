//! Editable guided lessons loaded from `content/lessons.toml`.

use serde::Deserialize;

const LESSONS_TOML: &str = include_str!("../../../content/lessons.toml");

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Lesson {
    pub id: String,
    pub stage: String,
    pub title: String,
    pub summary: String,
    pub body: String,
    #[serde(default)]
    pub examples: Vec<String>,
}

#[derive(Deserialize)]
struct LessonsFile {
    lessons: Vec<Lesson>,
}

pub fn load_lessons() -> Vec<Lesson> {
    toml::from_str::<LessonsFile>(LESSONS_TOML)
        .map(|f| f.lessons)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_starter_lessons() {
        let list = load_lessons();
        assert!(list.len() >= 5);
        assert!(list.iter().all(|l| !l.title.is_empty() && !l.body.is_empty()));
    }
}
