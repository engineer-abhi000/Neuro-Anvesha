package org.neuroanvesha.analysis;

import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;

import static org.junit.jupiter.api.Assertions.*;

class AnalysisProviderConfigurationTest {
    private final ApplicationContextRunner contextRunner = new ApplicationContextRunner()
            .withUserConfiguration(FastApiAnalysisProviderConfiguration.class);

    @Test
    void registersExactlyOneUnavailableProviderWhenNoUrlIsConfigured() {
        contextRunner.run(context -> {
            assertNull(context.getStartupFailure());
            assertEquals(1, context.getBeansOfType(AnalysisProvider.class).size());
            AnalysisProvider provider = context.getBean(AnalysisProvider.class);
            assertTrue(provider instanceof UnconfiguredAnalysisProvider);
            assertThrows(AnalysisUnavailableException.class, () -> provider.classify(null));
        });
    }

    @Test
    void customProviderReplacesFallbackWithoutDuplicateBeans() {
        AnalysisProvider customProvider = input -> null;
        contextRunner.withBean(AnalysisProvider.class, () -> customProvider).run(context -> {
            assertNull(context.getStartupFailure());
            assertEquals(1, context.getBeansOfType(AnalysisProvider.class).size());
            assertSame(customProvider, context.getBean(AnalysisProvider.class));
        });
    }

    @Test
    void configuresHttpProviderOnlyWhenExternalBaseUrlIsPresent() {
        contextRunner.withPropertyValues("neuroanvesha.ai-service.base-url=http://127.0.0.1:8000")
                .run(context -> {
                    assertNull(context.getStartupFailure());
                    assertEquals(1, context.getBeansOfType(AnalysisProvider.class).size());
                    assertTrue(context.getBean(AnalysisProvider.class) instanceof FastApiAnalysisProvider);
                });
    }
}
