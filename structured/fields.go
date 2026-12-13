package structured

import (
	"cmp"
	"encoding/json"
	"reflect"
	"slices"
	"strings"
	"sync"
	"unicode"
)

var unmarshalerType = reflect.TypeFor[json.Unmarshaler]()

// decodingTargetType returns the type whose fields encoding/json will match,
// or nil when decoding is delegated to a custom unmarshaler.
func decodingTargetType(target reflect.Type) reflect.Type {
	for target != nil && target.Kind() == reflect.Pointer {
		if target.Implements(unmarshalerType) {
			return nil
		}
		target = target.Elem()
	}
	if target != nil && reflect.PointerTo(target).Implements(unmarshalerType) {
		return nil
	}
	return target
}

type jsonTargetField struct {
	name   string
	index  []int
	typ    reflect.Type
	tagged bool
}

type jsonFieldSet struct {
	exact  map[string]*jsonTargetField
	folded map[string]*jsonTargetField
}

var jsonFieldCache sync.Map // map[reflect.Type]jsonFieldSet

func cachedJSONFields(target reflect.Type) jsonFieldSet {
	if cached, ok := jsonFieldCache.Load(target); ok {
		return cached.(jsonFieldSet)
	}
	fields := buildJSONFields(target)
	actual, _ := jsonFieldCache.LoadOrStore(target, fields)
	return actual.(jsonFieldSet)
}

// buildJSONFields mirrors encoding/json's field selection so collision checks
// apply only when two input keys resolve to the same Go struct field.
func buildJSONFields(target reflect.Type) jsonFieldSet {
	current := []jsonTargetField{}
	next := []jsonTargetField{{typ: target}}
	var count, nextCount map[reflect.Type]int
	visited := make(map[reflect.Type]bool)
	var fields []jsonTargetField

	for len(next) > 0 {
		current, next = next, current[:0]
		count, nextCount = nextCount, make(map[reflect.Type]int)
		for _, parent := range current {
			if visited[parent.typ] {
				continue
			}
			visited[parent.typ] = true
			for i := 0; i < parent.typ.NumField(); i++ {
				structField := parent.typ.Field(i)
				if structField.Anonymous {
					embedded := structField.Type
					if embedded.Kind() == reflect.Pointer {
						embedded = embedded.Elem()
					}
					if !structField.IsExported() && embedded.Kind() != reflect.Struct {
						continue
					}
				} else if !structField.IsExported() {
					continue
				}

				tag := structField.Tag.Get("json")
				if tag == "-" {
					continue
				}
				name, _, _ := strings.Cut(tag, ",")
				if !validJSONTag(name) {
					name = ""
				}
				index := make([]int, len(parent.index)+1)
				copy(index, parent.index)
				index[len(parent.index)] = i

				fieldType := structField.Type
				if fieldType.Name() == "" && fieldType.Kind() == reflect.Pointer {
					fieldType = fieldType.Elem()
				}
				if name != "" || !structField.Anonymous || fieldType.Kind() != reflect.Struct {
					tagged := name != ""
					if name == "" {
						name = structField.Name
					}
					field := jsonTargetField{name: name, index: index, typ: fieldType, tagged: tagged}
					fields = append(fields, field)
					if count[parent.typ] > 1 {
						fields = append(fields, field)
					}
					continue
				}

				nextCount[fieldType]++
				if nextCount[fieldType] == 1 {
					next = append(next, jsonTargetField{index: index, typ: fieldType})
				}
			}
		}
	}

	slices.SortFunc(fields, func(a, b jsonTargetField) int {
		if order := strings.Compare(a.name, b.name); order != 0 {
			return order
		}
		if order := cmp.Compare(len(a.index), len(b.index)); order != 0 {
			return order
		}
		if a.tagged != b.tagged {
			if a.tagged {
				return -1
			}
			return 1
		}
		return slices.Compare(a.index, b.index)
	})

	selected := fields[:0]
	for advance, i := 0, 0; i < len(fields); i += advance {
		for advance = 1; i+advance < len(fields) && fields[i+advance].name == fields[i].name; advance++ {
		}
		if advance == 1 {
			selected = append(selected, fields[i])
			continue
		}
		if dominant, ok := dominantJSONField(fields[i : i+advance]); ok {
			selected = append(selected, dominant)
		}
	}
	fields = selected
	slices.SortFunc(fields, func(a, b jsonTargetField) int {
		return slices.Compare(a.index, b.index)
	})

	exact := make(map[string]*jsonTargetField, len(fields))
	folded := make(map[string]*jsonTargetField, len(fields))
	for i := range fields {
		field := &fields[i]
		field.typ = typeByJSONFieldIndex(target, field.index)
		exact[field.name] = field
		foldedName := foldName(field.name)
		if folded[foldedName] == nil {
			folded[foldedName] = field
		}
	}
	return jsonFieldSet{exact: exact, folded: folded}
}

func dominantJSONField(fields []jsonTargetField) (jsonTargetField, bool) {
	if len(fields) > 1 && len(fields[0].index) == len(fields[1].index) && fields[0].tagged == fields[1].tagged {
		return jsonTargetField{}, false
	}
	return fields[0], true
}

func typeByJSONFieldIndex(target reflect.Type, index []int) reflect.Type {
	for _, fieldIndex := range index {
		if target.Kind() == reflect.Pointer {
			target = target.Elem()
		}
		target = target.Field(fieldIndex).Type
	}
	return target
}

func validJSONTag(name string) bool {
	if name == "" {
		return false
	}
	for _, r := range name {
		switch {
		case strings.ContainsRune("!#$%&()*+-./:;<=>?@[]^_{|}~ ", r):
		case !unicode.IsLetter(r) && !unicode.IsDigit(r):
			return false
		}
	}
	return true
}
