####################################################
# Makefile for building MagAOX Qt GUIs
#
# The only thing that needs to be customized here is TARGET. The
# remaining app-specific details are handled by the Qt .pro file.
#
# Usage: In the folder of a GUI app, create a Makefile with a minimum of:
#       TARGET=<name>
#       include ../../../Make/magAOXGUI.mk
#
# and optionally, before the include, the taskbar icon (see desktop_install):
#       ICON=<file in gui/resources/icons>
#
####################################################



# Resolve a qmake binary. Rocky 9's qt5-devel ships only qmake-qt5, while
# Ubuntu's qtchooser provides plain qmake.

QMAKE ?= qmake
QMAKE_PATH := $(shell which $(QMAKE) 2>/dev/null)

ifeq "$(QMAKE_PATH)" ""
  QMAKE := qmake-qt5
  QMAKE_PATH := $(shell which $(QMAKE) 2>/dev/null)
endif

# Cleaning must also work on systems without Qt development tools.
ifneq ($(MAKECMDGOALS),clean)
ifeq "$(QMAKE_PATH)" ""
  $(error No qmake found on PATH (are the Qt development libraries installed?))
endif
endif

QMAKE_PROJECT := $(TARGET).pro
QMAKE_MAKEFILE := makefile.$(TARGET)

# Most GUIs share the common qmake settings in gui/apps/magaoxQtApp.pri.
# Generate the qmake makefile only when those inputs change instead of
# regenerating it on every install pass.
QMAKE_DEPS := $(QMAKE_PROJECT) ../magaoxQtApp.pri

# Optional: ICON=<file in gui/resources/icons, or icon-theme name>
# (see desktop_install below)
ifneq ($(ICON),)
  DESKTOP_INSTALL := desktop_install
endif


##############################


all: $(TARGET)

.PHONY: $(TARGET)
$(TARGET): $(QMAKE_MAKEFILE)
	$(MAKE) -f $(QMAKE_MAKEFILE)

$(QMAKE_MAKEFILE): $(QMAKE_DEPS)
	$(QMAKE) -makefile $(QMAKE_PROJECT)

install: $(TARGET) $(DESKTOP_INSTALL)
	sudo install bin/$(TARGET) /usr/local/bin

# Taskbar/launcher icon. Under Wayland, Qt 5 can't hand the compositor the
# icon set with setWindowIcon(); KDE/GNOME instead look up a .desktop file
# named after the window's app ID, which Qt sets to the executable name. So
# when a GUI's Makefile sets ICON, install <TARGET>.desktop pointing at it.
# NoDisplay keeps it out of application menus. ICON is either
#   - a 256x256 file in gui/resources/icons (the same one its .ui uses for
#     windowIcon), installed into the hicolor theme as magaox-<name>, or
#   - a bare icon-theme name with no extension (e.g. `configure`), used as is.
ICON_DIR := /usr/local/share/icons/hicolor/256x256/apps
ifneq ($(suffix $(ICON)),)
  ICON_NAME := magaox-$(basename $(ICON))
else
  ICON_NAME := $(ICON)
endif
DESKTOP_FILE := /usr/local/share/applications/$(TARGET).desktop

.PHONY: desktop_install
desktop_install:
ifneq ($(suffix $(ICON)),)
	sudo install -D --mode=0644 ../../resources/icons/$(ICON) $(ICON_DIR)/$(ICON_NAME)$(suffix $(ICON))
endif
	printf '%s\n' '[Desktop Entry]' 'Type=Application' 'Name=$(TARGET)' \
		'Exec=$(TARGET)' 'Icon=$(ICON_NAME)' 'NoDisplay=true' \
		| sudo install -D --mode=0644 /dev/stdin $(DESKTOP_FILE)

# A stale generated makefile can rerun qmake during distclean. Only recurse
# when qmake and the generated makefile are both present.
clean:
ifneq (,$(QMAKE_PATH))
ifneq (,$(wildcard ./$(QMAKE_MAKEFILE)))
	$(MAKE) -f $(QMAKE_MAKEFILE) distclean
endif
endif
	rm -f *~ $(QMAKE_MAKEFILE) .qmake.stash
	rm -f bin/$(TARGET)
	rm -rf bin moc obj res ui
