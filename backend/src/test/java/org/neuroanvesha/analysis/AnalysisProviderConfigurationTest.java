package org.neuroanvesha.analysis;

import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.runner.ApplicationContextRunner;

import static org.junit.jupiter.api.Assertions.*;

class AnalysisProviderConfigurationTest {
    private final ApplicationContextRunner contextRunner = new ApplicationContextRunner()
            .withUserConfiguration(AnalysisProviderConfiguration.class);

    @Test
    void registersExactlyOneUnavailableProviderWhenNoCustomProviderExists() {
        contextRunner.run(context -> {
            assertNull(context.getStartupFailure());
            assertEquals(1, context.getBeansOfType(AnalysisProvider.class).size());
            AnalysisProvider provider = context.getBean(AnalysisProvider.class);
            assertTrue(provider instanceof UnconfiguredAnalysisProvider);
            assertThrows(AnalysisUnavailableException.class,
                    () -> provider.classify(UUID.randomUUID(), UUID.randomUUID()));
        });
    }

    @Test
    void customProviderReplacesFallbackWithoutDuplicateBeans() {
        AnalysisProvider customProvider = (scanId, modelVersionId) -> null;
        contextRunner.withBean(AnalysisProvider.class, () -> customProvider).run(context -> {
            assertNull(context.getStartupFailure());
            assertEquals(1, context.getBeansOfType(AnalysisProvider.class).size());
            assertSame(customProvider, context.getBean(AnalysisProvider.class));
        });
    }
}
