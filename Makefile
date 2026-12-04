APP_NAME := LiveTranslate
PROJECT := swift/LiveTranslate.xcodeproj
SCHEME := LiveTranslate
DERIVED := swift/build
APP := $(DERIVED)/Build/Products/Debug/$(APP_NAME).app

.PHONY: generate build run clean

generate:
	cd swift && xcodegen generate

build: generate
	xcodebuild -project $(PROJECT) -scheme $(SCHEME) -configuration Debug -derivedDataPath $(DERIVED) -destination 'platform=macOS' build

run: build
	open "$(APP)"

clean:
	rm -rf swift/build swift/DerivedData
